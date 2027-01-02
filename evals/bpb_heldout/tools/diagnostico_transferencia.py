#!/usr/bin/env python3
"""Diagnóstico de transferencia, descomposición por repetición, FLORES y GGUF.

Reutiliza directamente el núcleo de ventaneo y bytes por token de contexto_core.py
(lm-evaluation-harness 0.4.13) y ofrece cuatro módulos independientes:

  A. Evaluación en una sola pasada por token sobre los 600 documentos del examen
     congelado v1.2, estratificada en 2×2:
       {boletines_v0, persus_v1} × {repeat_3gram, novel_3gram}
     (además de repeat_2gram/novel_2gram y repeat_4gram/novel_4gram), guardando
     resúmenes por documento para bootstrap pareado exacto.
  B. Evaluación externa fuera de dominio (OOD) sobre FLORES devtest (FLORES+ o FLORES-200)
     (spa_Latn, cat_Latn, glg_Latn, eus_Latn) con el mismo tokenizador oficial y
     ventaneo fijo de 1.000 tokens.
  C. Auditoría automatizada de desplegabilidad GGUF / llama.cpp sin cargar los
     pesos completos en RAM (cabeceras safetensors + regla ne[0] % 256 == 0).
  D. Comparador de bootstrap pareado estratificado (5.000 réplicas por defecto,
     semilla 20261228) entre dos JSON generados por esta herramienta.

Uso típico (desde la raíz de parametro-golfo):
  python evals/bpb_heldout/tools/diagnostico_transferencia.py \\
      --modelo ruta/al/checkpoint --repo . [--flores-dir ruta/flores] \\
      [--dtype auto|fp16|fp32|bf16] [--salida diag.json]

  python evals/bpb_heldout/tools/diagnostico_transferencia.py \\
      --comparar-json a.json b.json [--replicates 5000] [--seed 20261228] \\
      [--salida bootstrap.json]

  python evals/bpb_heldout/tools/diagnostico_transferencia.py \\
      --audit-gguf ruta/al/checkpoint [--salida gguf.json]
"""
import argparse
import hashlib
import json
import math
import random
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Permitir importar contexto_core tanto dentro del árbol de parametro-golfo como
# cuando se ejecuta de forma externa pasando --repo.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from contexto_core import (  # noqa: E402
        CTX,
        LANGS,
        LN2,
        PESOS,
        PREFIX_TOKEN_ID,
        cargar_manifiesto,
        ponderado,
        tabla_bytes_token,
        ventanas_doc,
    )
except ImportError:
    _repo_hint = None
    for _idx, _arg in enumerate(sys.argv):
        if _arg == "--repo" and _idx + 1 < len(sys.argv):
            _repo_hint = Path(sys.argv[_idx + 1])
            break
        if _arg.startswith("--repo="):
            _repo_hint = Path(_arg.split("=", 1)[1])
            break
    if _repo_hint is not None:
        _tools_dir = _repo_hint / "evals" / "bpb_heldout" / "tools"
        if str(_tools_dir) not in sys.path:
            sys.path.insert(0, str(_tools_dir))
    try:
        from contexto_core import (  # noqa: E402
            CTX,
            LANGS,
            LN2,
            PESOS,
            PREFIX_TOKEN_ID,
            cargar_manifiesto,
            ponderado,
            tabla_bytes_token,
            ventanas_doc,
        )
    except ImportError:
        # Constantes compatibles con contexto_core.py para modos que no requieren
        # ventaneo (p. ej. --audit-gguf o --comparar-json en entornos mínimos).
        LANGS = ["es", "ca", "gl", "eu"]
        PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
        CTX = 1000
        PREFIX_TOKEN_ID = 1
        LN2 = math.log(2)
        cargar_manifiesto = None
        tabla_bytes_token = None
        ventanas_doc = None

        def ponderado(bpb_por_lang):
            """BPB ponderado 0,4·ES + 0,2·CA + 0,2·GL + 0,2·EU."""
            return sum(PESOS[l] * bpb_por_lang[l] for l in LANGS)

# Después del bloque anterior: con --repo, sys.path ya apunta a tools/ (también en Docker).
from bootstrap_pareado import percentil  # noqa: E402


N_GRAMAS = (2, 3, 4)
SOURCE_SETS = ("boletines_v0", "persus_v1")
# (dataset de HF, revisión fijada, nombre de la versión, columna de texto)
FLORES_HF = (
    ("openlanguagedata/flores_plus", "678db6d442be1fba659c835c24dffb50e079ce38", "FLORES+", "text"),
    ("facebook/flores", "71abf77d8b7beb5cfef59898d6b24d92ab7654fc", "FLORES-200", "sentence"),
)
FLORES_LANG_MAP = {
    "es": "spa_Latn",
    "ca": "cat_Latn",
    "gl": "glg_Latn",
    "eu": "eus_Latn",
}
LLAMA_CPP_ARCHITECTURES = frozenset({
    "GPTNeoXForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen2ForCausalLM",
    "LlamaForCausalLM",
    "Glm4MoeForCausalLM",
    "Glm4ForCausalLM",
    "Olmo2ForCausalLM",
    "Olmo3ForCausalLM",
    "Lfm2ForCausalLM",
    "BitNetForCausalLM",
})
# Bits por peso usados en la estimación analítica GGUF
BPW_EMB_Q4_K = 4.5
BPW_TQ2_0 = 2.0625
BPW_FALLBACK_Q4_0 = 4.50
BPW_FP32 = 32.0

_RE_ROUTER_GATE = re.compile(r"(^|\.)gate\.weight$")


# ---------------------------------------------------------------- utilidades
def _exigir_contexto_core():
    if ventanas_doc is None or tabla_bytes_token is None or cargar_manifiesto is None:
        raise ImportError(
            "No se pudo importar contexto_core.py. Ejecuta este script dentro de "
            "parametro-golfo o pasa --repo RUTA_AL_REPO."
        )


def _hay_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _resolver_max_len_modelo(config):
    """Mismo orden que resolve_max_length de lm-eval 0.4.13."""
    cfg = getattr(config, "text_config", None) or config
    for attr in ("n_positions", "max_position_embeddings", "n_ctx"):
        v = getattr(cfg, attr, None)
        if v is not None:
            return int(v)
    return None


def _leer_config_json(modelo_dir):
    cfg_path = Path(modelo_dir) / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"falta config.json en {modelo_dir}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- seguridad
def verificar_seguridad_modelo(modelo_dir, codigo_revisado=False):
    """Comprueba config.json antes de cargar cualquier clase de transformers.

    Mismo contrato que leaderboard/verificar.py: si el checkpoint define auto_map,
    aborta salvo que se pase --codigo-revisado, y rechaza referencias a otros
    repositorios sin revisión fijada ('--' en auto_map).

    Devuelve True si el modelo tiene auto_map (y se autorizó ejecutarlo).
    """
    modelo_path = Path(modelo_dir)
    if not modelo_path.is_dir():
        raise ValueError(
            f"{modelo_dir}: se requiere una carpeta local descargada con config.json "
            "para inspeccionar auto_map antes de cargar el modelo."
        )
    cfg = _leer_config_json(modelo_path)
    auto_map = cfg.get("auto_map")
    if auto_map and not codigo_revisado:
        raise ValueError(
            f"{modelo_path.name}: el modelo trae código propio (auto_map). "
            "Léelo en la revisión fijada y repite con --codigo-revisado."
        )
    if auto_map and "--" in json.dumps(auto_map):
        raise ValueError(
            f"{modelo_path.name}: auto_map apunta a otro repositorio sin revisión fijada."
        )
    return bool(auto_map)


# ---------------------------------------------------------------- repetición n-gramas
def clasificar_repeticiones_ventana(inp, cont, start, c, ns=N_GRAMAS):
    """Clasifica cada token predicho en una ventana como repeat/novel para cada n.

    Para cada token cont[j] en la posición causal pos = c + j - 1 - start, el
    contexto causal activo visible para el modelo es ctx_ids = inp[:pos + 1].
    El n-grama que termina en tid = cont[j] es:
      (inp[pos - n + 2], ..., inp[pos], tid)
    y se marca como repeat si y solo si pos >= n - 1 y ese n-grama exacto ya
    ocurrió antes dentro de inp[:pos + 1] (sin ningún lookahead).

    Usa seguimiento incremental O(1) amortizado por ventana mediante conjuntos.
    Devuelve dict {n: [bool, ...]} con longitud len(cont).
    """
    ns_validos = tuple(sorted(set(int(n) for n in ns)))
    vistos = {n: set() for n in ns_validos}
    out = {n: [] for n in ns_validos}
    p = 0  # próximo índice de inp aún no incorporado a los n-gramas vistos

    for j, tid in enumerate(cont):
        pos = c + j - 1 - start
        if pos < 0:
            raise ValueError("token truncado fuera de la ventana activa (pos < 0)")
        if pos >= len(inp):
            raise ValueError(f"posición {pos} fuera de rango para inp de longitud {len(inp)}")
        # Incorporar todos los n-gramas completamente contenidos en inp[:pos + 1]
        while p < pos:
            p += 1
            for n in ns_validos:
                if p >= n - 1:
                    vistos[n].add(tuple(inp[p - n + 1:p + 1]))
        # Comprobar si el n-grama que termina en tid ya apareció en inp[:pos + 1]
        for n in ns_validos:
            if pos >= n - 1:
                ng = tuple(inp[pos - n + 2:pos + 1]) + (tid,)
                out[n].append(ng in vistos[n])
            else:
                out[n].append(False)
    return out


# ---------------------------------------------------------------- agregación
def _resumen_celda(bits, nbytes, n_tokens):
    return {
        "bits": bits,
        "bytes": nbytes,
        "n_tokens": n_tokens,
        "bpb": (bits / nbytes) if nbytes else None,
    }


def _agregar_grupo_con_ponderado(agg_por_lang):
    """Dada {lang: [bits, bytes, n_tokens]}, devuelve dict con por_lengua, micro y ponderado."""
    por_lang = {}
    tb = tby = tn = 0
    for l in LANGS:
        bits, nbytes, n_tok = agg_por_lang.get(l, (0.0, 0, 0))
        por_lang[l] = _resumen_celda(bits, nbytes, n_tok)
        tb += bits
        tby += nbytes
        tn += n_tok
    micro = _resumen_celda(tb, tby, tn)
    bpb_langs = {l: por_lang[l]["bpb"] for l in LANGS}
    pond = ponderado(bpb_langs) if all(v is not None for v in bpb_langs.values()) else None
    return {
        "por_lengua": por_lang,
        "micro": micro,
        "bpb_ponderado": pond,
    }


def construir_resumen_examen(docs_res, ns=N_GRAMAS):
    """Construye tablas de BPB global, por source_set y matriz 2×2 desde docs_res."""
    lang_agg = {l: [0.0, 0, 0] for l in LANGS}
    lang_src_agg = {(l, ss): [0.0, 0, 0] for l in LANGS for ss in SOURCE_SETS}
    src_agg = {ss: {l: [0.0, 0, 0] for l in LANGS} for ss in SOURCE_SETS}

    # Para cada n: overall repeat/novel y 2x2 source_set x repeat/novel
    rep_agg = {
        n: {estado: {l: [0.0, 0, 0] for l in LANGS} for estado in ("repeat", "novel")}
        for n in ns
    }
    celdas_agg = {
        n: {
            ss: {estado: {l: [0.0, 0, 0] for l in LANGS} for estado in ("repeat", "novel")}
            for ss in SOURCE_SETS
        }
        for n in ns
    }

    for d in docs_res:
        l = d["lang"]
        ss = d["source_set"]
        lang_agg[l][0] += d["bits"]
        lang_agg[l][1] += d["bytes"]
        lang_agg[l][2] += d["n_tokens"]
        if (l, ss) in lang_src_agg:
            lang_src_agg[(l, ss)][0] += d["bits"]
            lang_src_agg[(l, ss)][1] += d["bytes"]
            lang_src_agg[(l, ss)][2] += d["n_tokens"]
            src_agg[ss][l][0] += d["bits"]
            src_agg[ss][l][1] += d["bytes"]
            src_agg[ss][l][2] += d["n_tokens"]
        for n in ns:
            for estado in ("repeat", "novel"):
                b = d[f"bits_{estado}_{n}gram"]
                by = d[f"bytes_{estado}_{n}gram"]
                nt = d[f"n_tokens_{estado}_{n}gram"]
                rep_agg[n][estado][l][0] += b
                rep_agg[n][estado][l][1] += by
                rep_agg[n][estado][l][2] += nt
                if ss in celdas_agg[n]:
                    celdas_agg[n][ss][estado][l][0] += b
                    celdas_agg[n][ss][estado][l][1] += by
                    celdas_agg[n][ss][estado][l][2] += nt

    por_lengua = {l: _resumen_celda(*lang_agg[l]) for l in LANGS}
    pond_total = (
        ponderado({l: por_lengua[l]["bpb"] for l in LANGS})
        if all(por_lengua[l]["bpb"] is not None for l in LANGS)
        else None
    )
    por_lengua_source = {
        f"{l}/{ss}": _resumen_celda(*lang_src_agg[(l, ss)])
        for l in LANGS
        for ss in SOURCE_SETS
        if lang_src_agg[(l, ss)][2] > 0
    }
    por_source = {ss: _agregar_grupo_con_ponderado(src_agg[ss]) for ss in SOURCE_SETS}

    descomp_por_n = {}
    for n in ns:
        clave_n = f"{n}gram"
        rep_out = _agregar_grupo_con_ponderado(rep_agg[n]["repeat"])
        nov_out = _agregar_grupo_con_ponderado(rep_agg[n]["novel"])
        tot_by = rep_out["micro"]["bytes"] + nov_out["micro"]["bytes"]
        tot_tok = rep_out["micro"]["n_tokens"] + nov_out["micro"]["n_tokens"]
        celdas_out = {}
        frac_bytes_src = {}
        for ss in SOURCE_SETS:
            r_s = _agregar_grupo_con_ponderado(celdas_agg[n][ss]["repeat"])
            v_s = _agregar_grupo_con_ponderado(celdas_agg[n][ss]["novel"])
            celdas_out[f"{ss}/repeat_{clave_n}"] = r_s
            celdas_out[f"{ss}/novel_{clave_n}"] = v_s
            sb = r_s["micro"]["bytes"] + v_s["micro"]["bytes"]
            st = r_s["micro"]["n_tokens"] + v_s["micro"]["n_tokens"]
            frac_bytes_src[ss] = {
                "repeat_frac_bytes": (r_s["micro"]["bytes"] / sb) if sb else None,
                "repeat_frac_tokens": (r_s["micro"]["n_tokens"] / st) if st else None,
            }
        descomp_por_n[clave_n] = {
            f"repeat_{clave_n}": rep_out,
            f"novel_{clave_n}": nov_out,
            "repeat_frac_bytes": (rep_out["micro"]["bytes"] / tot_by) if tot_by else None,
            "repeat_frac_tokens": (rep_out["micro"]["n_tokens"] / tot_tok) if tot_tok else None,
            "por_source_frac": frac_bytes_src,
            "celdas_2x2": celdas_out,
        }

    return {
        "por_lengua": por_lengua,
        "bpb_ponderado": pond_total,
        "por_lengua_source": por_lengua_source,
        "por_source": por_source,
        "matriz_2x2": descomp_por_n["3gram"],
        "descomposicion_ngramas": descomp_por_n,
    }


# ---------------------------------------------------------------- carga modelo
def _resolver_dtype(dtype_str):
    import torch

    mapa = {
        "auto": "auto",
        "fp16": torch.float16,
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
    }
    if dtype_str not in mapa:
        raise ValueError(f"dtype inválido: {dtype_str} (opciones: {', '.join(mapa)})")
    return mapa[dtype_str]


def cargar_modelo(modelo_dir, device, dtype_str="auto", codigo_revisado=False):
    """Inspecciona seguridad y carga el modelo causal HF en modo evaluación."""
    import torch
    from transformers import AutoModelForCausalLM

    con_codigo = verificar_seguridad_modelo(modelo_dir, codigo_revisado=codigo_revisado)
    torch_dtype = _resolver_dtype(dtype_str)
    kwargs = {"torch_dtype": torch_dtype}
    if con_codigo:
        kwargs["trust_remote_code"] = True
    try:
        model = AutoModelForCausalLM.from_pretrained(str(modelo_dir), **kwargs)
    except TypeError:
        # Compatibilidad con transformers donde el argumento es `dtype`
        kwargs.pop("torch_dtype", None)
        kwargs["dtype"] = torch_dtype
        model = AutoModelForCausalLM.from_pretrained(str(modelo_dir), **kwargs)
    model.to(device).eval()
    return model, con_codigo


# ---------------------------------------------------------------- Módulo A
def evaluar_examen_2x2(
    model,
    repo,
    tok,
    byte_len,
    max_len=CTX,
    prefix_token_id=PREFIX_TOKEN_ID,
    batch_size=16,
    device="cpu",
    limite_docs=None,
):
    """Evalúa los 600 documentos congelados en una pasada con clasificación 2/3/4-grama."""
    import torch

    repo = Path(repo)
    docs_res = []
    for lang in LANGS:
        path = repo / "evals" / "bpb_heldout" / "data" / f"bpb_{lang}.jsonl"
        lineas = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if limite_docs:
            lineas = lineas[:limite_docs]

        doc_acc = {}
        por_longitud = defaultdict(list)
        for linea in lineas:
            d = json.loads(linea)
            text = d["text"]
            enc = tok.encode(text)
            ids = enc.ids
            bl = [byte_len[t] for t in ids]
            expected_bytes = len(text.encode("utf-8"))
            if sum(bl) != expected_bytes:
                raise ValueError(f"bytes por token no cuadran en {d['id']}: {sum(bl)} != {expected_bytes}")
            rec = {
                "lang": lang,
                "id": d["id"],
                "source_set": d.get("source_set"),
                "bytes": 0,
                "bits": 0.0,
                "n_tokens": 0,
            }
            for n in N_GRAMAS:
                for estado in ("repeat", "novel"):
                    rec[f"bits_{estado}_{n}gram"] = 0.0
                    rec[f"bytes_{estado}_{n}gram"] = 0
                    rec[f"n_tokens_{estado}_{n}gram"] = 0
            doc_acc[d["id"]] = rec
            ws = ventanas_doc(ids, max_seq_len=max_len, prefix_token=prefix_token_id)
            for w in ws:
                full = w["ctx"] + w["cont"]
                inp = full[-(max_len + 1):][:-1]
                start = max(0, len(full) - (max_len + 1))
                c = len(w["ctx"])
                por_longitud[len(inp)].append((d["id"], w, inp, start, c, bl))

        for _, items in sorted(por_longitud.items()):
            for i in range(0, len(items), batch_size):
                batch = items[i:i + batch_size]
                with torch.no_grad():
                    x = torch.tensor([it[2] for it in batch], dtype=torch.long, device=device)
                    logits = model(x).logits.float()
                    logprobs = torch.log_softmax(logits, dim=-1)
                for bi, (doc_id, w, inp, start, c, bl) in enumerate(batch):
                    rec = doc_acc[doc_id]
                    lp = logprobs[bi]
                    reps = clasificar_repeticiones_ventana(inp, w["cont"], start, c, ns=N_GRAMAS)
                    for j, tid in enumerate(w["cont"]):
                        pos = c + j - 1 - start
                        nll = -float(lp[pos, tid])
                        bits = nll / LN2
                        nbytes = bl[w["ini"] + j]
                        rec["bits"] += bits
                        rec["bytes"] += nbytes
                        rec["n_tokens"] += 1
                        for n in N_GRAMAS:
                            estado = "repeat" if reps[n][j] else "novel"
                            rec[f"bits_{estado}_{n}gram"] += bits
                            rec[f"bytes_{estado}_{n}gram"] += nbytes
                            rec[f"n_tokens_{estado}_{n}gram"] += 1

        for doc_id in sorted(doc_acc):
            docs_res.append(doc_acc[doc_id])
        print(f"  [examen] {lang}: {len(lineas)} docs procesados", flush=True)

    resumen = construir_resumen_examen(docs_res, ns=N_GRAMAS)
    resumen["n_docs"] = len(docs_res)
    resumen["documentos"] = docs_res
    return resumen


# ---------------------------------------------------------------- Módulo B
def _cargar_flores_desde_dir(flores_dir, limite_docs=None):
    """Carga FLORES devtest desde una carpeta local (sin red). Guarda el sha256 de cada fichero."""
    base = Path(flores_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"carpeta FLORES no encontrada: {flores_dir}")
    data = {}
    hashes = {}
    for lang, code in FLORES_LANG_MAP.items():
        candidatos = [
            base / f"{lang}.jsonl",
            base / f"{code}.jsonl",
            base / f"{code}.devtest",
            base / "devtest" / f"{code}.devtest",
            base / f"{lang}.devtest",
            base / f"{code}.txt",
            base / f"{lang}.txt",
        ]
        archivo = next((p for p in candidatos if p.is_file()), None)
        if archivo is None:
            raise FileNotFoundError(
                f"no se encontró archivo FLORES para {lang} ({code}) en {flores_dir}"
            )
        hashes[archivo.name] = hashlib.sha256(archivo.read_bytes()).hexdigest()
        sentencias = []
        if archivo.suffix == ".jsonl":
            for idx, linea in enumerate(archivo.read_text(encoding="utf-8").splitlines()):
                if not linea.strip():
                    continue
                obj = json.loads(linea)
                txt = obj.get("text")
                if txt is None:
                    txt = obj.get("sentence", "")
                sid = str(obj.get("id", f"{code}_{idx}"))
                sentencias.append({"id": sid, "text": txt})
        else:
            for idx, linea in enumerate(archivo.read_text(encoding="utf-8").splitlines()):
                txt = linea.strip()
                if not txt:
                    continue
                sentencias.append({"id": f"{code}_{idx}", "text": txt})
        if limite_docs:
            sentencias = sentencias[:limite_docs]
        data[lang] = sentencias
    return data, {"origen": "local", "carpeta": base.resolve().name, "version": "no declarada", "sha256": hashes}


def _descargar_flores_hf(cache_dir=None, limite_docs=None):
    """Descarga FLORES devtest de Hugging Face: FLORES+ y, si falla, FLORES-200."""
    from datasets import load_dataset

    ultimo_error = None
    for repo_hf, revision, version, columna in FLORES_HF:
        try:
            data = {}
            for lang, code in FLORES_LANG_MAP.items():
                ds = load_dataset(repo_hf, code, split="devtest", revision=revision, cache_dir=cache_dir)
                sentencias = []
                for idx, row in enumerate(ds):
                    txt = row.get(columna)
                    if txt is None:
                        txt = row.get("sentence") or row.get("text") or ""
                    sid = str(row.get("id", f"{code}_{idx}"))
                    sentencias.append({"id": sid, "text": txt})
                if limite_docs:
                    sentencias = sentencias[:limite_docs]
                data[lang] = sentencias
            return data, {
                "origen": "huggingface",
                "dataset": repo_hf,
                "revision": revision,
                "version": version,
                "split": "devtest",
            }
        except Exception as exc:
            ultimo_error = exc
    raise RuntimeError(f"no se pudo descargar FLORES desde HF: {ultimo_error}")


def evaluar_flores(
    model,
    tok,
    byte_len,
    flores_dir=None,
    flores_cache=None,
    max_len=CTX,
    prefix_token_id=PREFIX_TOKEN_ID,
    batch_size=16,
    device="cpu",
    limite_docs=None,
):
    """Evalúa FLORES devtest con el tokenizador oficial y ventaneo fijo."""
    import torch

    if flores_dir:
        data, fuente = _cargar_flores_desde_dir(flores_dir, limite_docs=limite_docs)
    else:
        data, fuente = _descargar_flores_hf(cache_dir=flores_cache, limite_docs=limite_docs)

    por_lengua = {}
    sentencias_out = []
    for lang in LANGS:
        items_lang = data[lang]
        sent_acc = {}
        por_longitud = defaultdict(list)
        for s in items_lang:
            text = s["text"]
            enc = tok.encode(text)
            ids = enc.ids
            bl = [byte_len[t] for t in ids]
            expected_bytes = len(text.encode("utf-8"))
            if sum(bl) != expected_bytes:
                raise ValueError(
                    f"FLORES {lang} {s['id']}: bytes por token ({sum(bl)}) != UTF-8 ({expected_bytes})"
                )
            sent_acc[s["id"]] = {
                "lang": lang,
                "id": s["id"],
                "bytes": 0,
                "bits": 0.0,
                "n_tokens": 0,
            }
            ws = ventanas_doc(ids, max_seq_len=max_len, prefix_token=prefix_token_id)
            for w in ws:
                full = w["ctx"] + w["cont"]
                inp = full[-(max_len + 1):][:-1]
                start = max(0, len(full) - (max_len + 1))
                c = len(w["ctx"])
                por_longitud[len(inp)].append((s["id"], w, inp, start, c, bl))

        for _, items in sorted(por_longitud.items()):
            for i in range(0, len(items), batch_size):
                batch = items[i:i + batch_size]
                with torch.no_grad():
                    x = torch.tensor([it[2] for it in batch], dtype=torch.long, device=device)
                    logits = model(x).logits.float()
                    logprobs = torch.log_softmax(logits, dim=-1)
                for bi, (sid, w, inp, start, c, bl) in enumerate(batch):
                    rec = sent_acc[sid]
                    lp = logprobs[bi]
                    for j, tid in enumerate(w["cont"]):
                        pos = c + j - 1 - start
                        nll = -float(lp[pos, tid])
                        rec["bits"] += nll / LN2
                        rec["bytes"] += bl[w["ini"] + j]
                        rec["n_tokens"] += 1

        tb = sum(r["bits"] for r in sent_acc.values())
        tby = sum(r["bytes"] for r in sent_acc.values())
        tn = sum(r["n_tokens"] for r in sent_acc.values())
        por_lengua[lang] = {
            "bits": tb,
            "bytes": tby,
            "n_tokens": tn,
            "n_sentences": len(sent_acc),
            "bpb": (tb / tby) if tby else None,
        }
        for sid in sorted(sent_acc):
            sentencias_out.append(sent_acc[sid])
        print(f"  [FLORES] {lang}: {len(sent_acc)} sentencias, BPB={por_lengua[lang]['bpb']:.4f}", flush=True)

    pond = (
        ponderado({l: por_lengua[l]["bpb"] for l in LANGS})
        if all(por_lengua[l]["bpb"] is not None for l in LANGS)
        else None
    )
    return {
        "fuente": fuente,
        "por_lengua": por_lengua,
        "bpb_ponderado": pond,
        "sentencias": sentencias_out,
    }


# ---------------------------------------------------------------- Módulo C
def _leer_shapes_safetensors(ruta):
    """Lee nombres y shapes de la cabecera (8 bytes de longitud + JSON) sin cargar tensores."""
    with open(ruta, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{ruta}: cabecera safetensors truncada")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"{ruta}: JSON de cabecera safetensors truncado")
        header = json.loads(header_bytes.decode("utf-8"))
    return {
        nombre: tuple(int(d) for d in meta["shape"])
        for nombre, meta in header.items()
        if nombre != "__metadata__"
    }


def _clasificar_tensor_gguf(nombre, shape):
    """Clasifica un tensor en: 'embedding', 'norm_bias_1d', 'router' o 'linear_expert'."""
    low = nombre.lower()
    if len(shape) < 2 or min(shape) <= 1:
        return "norm_bias_1d"
    if any(tok in low for tok in ("norm", "layernorm", "ln_")):
        return "norm_bias_1d"
    if low.endswith(".bias") or low == "bias" or "score_correction_bias" in low:
        return "norm_bias_1d"
    if any(tok in low for tok in ("embed", "wte", "wpe", "lm_head", "token_embd", "tok_embeddings")):
        return "embedding"
    if "router" in low:
        return "router"
    if _RE_ROUTER_GATE.search(low) and shape[0] <= 64:
        return "router"
    return "linear_expert"


_CLAVES_SOLO_CON_CONVERSOR = (
    "embedding_params", "router_params", "norm_bias_1d_params", "fp32_params",
    "tq2_0_eligible_params", "tq2_0_fallback_q4_0_params", "tq2_0_fallback_pct",
    "n_offending_tensors", "offending_shapes_summary", "offending_tensors",
    "gguf_est_bytes", "gguf_est_mb", "gguf_est_bpw", "gguf_ratio_vs_bf16",
)


def audit_gguf_deployability(modelo_dir):
    """Audita desplegabilidad nativa en llama.cpp y compatibilidad TQ2_0 (ne[0] % 256 == 0).

    Si la arquitectura no está en LLAMA_CPP_ARCHITECTURES no hay conversor que defina
    el papel ni la disposición de sus tensores, así que las cifras GGUF son None.
    """
    carpeta = Path(modelo_dir)
    cfg = _leer_config_json(carpeta)
    architectures = list(cfg.get("architectures") or [])
    model_type = cfg.get("model_type")
    auto_map = cfg.get("auto_map")
    has_auto_map = auto_map is not None
    native_hf = not has_auto_map
    llama_cpp_registered = bool(architectures) and all(a in LLAMA_CPP_ARCHITECTURES for a in architectures)

    st_files = sorted(carpeta.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"no hay archivos .safetensors en {carpeta}")

    tensores = {}
    duplicados = []
    for st in st_files:
        for nombre, shape in _leer_shapes_safetensors(st).items():
            if nombre in tensores:
                duplicados.append(nombre)
                continue
            tensores[nombre] = shape

    total_params = 0
    emb_params = 0
    fp32_params = 0
    router_params = 0
    norm_bias_1d_params = 0
    tq2_eligible_params = 0
    tq2_fallback_params = 0
    offending_tensors = []
    offending_shapes_counter = Counter()
    offending_shapes_params = defaultdict(int)

    for nombre in sorted(tensores):
        shape = tensores[nombre]
        n_params = math.prod(shape)
        total_params += n_params
        cat = _clasificar_tensor_gguf(nombre, shape)
        if cat == "embedding":
            emb_params += n_params
        elif cat == "router":
            router_params += n_params
            fp32_params += n_params
        elif cat == "norm_bias_1d":
            norm_bias_1d_params += n_params
            fp32_params += n_params
        else:
            ne0 = shape[-1]
            if ne0 % 256 == 0:
                tq2_eligible_params += n_params
            else:
                tq2_fallback_params += n_params
                offending_tensors.append({
                    "name": nombre,
                    "shape": list(shape),
                    "ne0": ne0,
                    "ne0_mod_256": ne0 % 256,
                    "params": n_params,
                })
                clave_shape = (tuple(shape), ne0 % 256)
                offending_shapes_counter[clave_shape] += 1
                offending_shapes_params[clave_shape] += n_params

    linear_total = tq2_eligible_params + tq2_fallback_params
    tq2_fallback_pct = (100.0 * tq2_fallback_params / linear_total) if linear_total else 0.0

    bf16_bytes = total_params * 2.0
    gguf_bits = (
        emb_params * BPW_EMB_Q4_K
        + tq2_eligible_params * BPW_TQ2_0
        + tq2_fallback_params * BPW_FALLBACK_Q4_0
        + fp32_params * BPW_FP32
    )
    gguf_est_bytes = gguf_bits / 8.0
    gguf_est_bpw = (gguf_bits / total_params) if total_params else 0.0

    offending_shapes_summary = [
        {
            "shape": list(sh),
            "ne0": sh[-1],
            "ne0_mod_256": modv,
            "count": offending_shapes_counter[(sh, modv)],
            "params": offending_shapes_params[(sh, modv)],
        }
        for (sh, modv) in sorted(offending_shapes_counter)
    ]

    audit = {
        "architectures": architectures,
        "model_type": model_type,
        "native_hf": native_hf,
        "has_auto_map": has_auto_map,
        "llama_cpp_registered": llama_cpp_registered,
        "safetensors_files": [p.name for p in st_files],
        "duplicate_tensors": duplicados,
        "total_params": total_params,
        "embedding_params": emb_params,
        "router_params": router_params,
        "norm_bias_1d_params": norm_bias_1d_params,
        "fp32_params": fp32_params,
        "tq2_0_eligible_params": tq2_eligible_params,
        "tq2_0_fallback_q4_0_params": tq2_fallback_params,
        "tq2_0_fallback_pct": tq2_fallback_pct,
        "n_offending_tensors": len(offending_tensors),
        "offending_shapes_summary": offending_shapes_summary,
        "offending_tensors": offending_tensors[:50],
        "bf16_bytes": bf16_bytes,
        "bf16_mb": bf16_bytes / (1024 * 1024),
        "gguf_est_bytes": gguf_est_bytes,
        "gguf_est_mb": gguf_est_bytes / (1024 * 1024),
        "gguf_est_bpw": gguf_est_bpw,
        "gguf_ratio_vs_bf16": (gguf_est_bytes / bf16_bytes) if bf16_bytes else None,
        "bpw_assumptions": {
            "embedding_q4_k": BPW_EMB_Q4_K,
            "tq2_0": BPW_TQ2_0,
            "fallback_q4_0": BPW_FALLBACK_Q4_0,
            "fp32": BPW_FP32,
        },
    }
    if not llama_cpp_registered:
        for clave in _CLAVES_SOLO_CON_CONVERSOR:
            audit[clave] = None
    return audit


# ---------------------------------------------------------------- Módulo D
def _extraer_docs(json_data, etiqueta):
    if "examen" in json_data and "documentos" in json_data["examen"]:
        return json_data["examen"]["documentos"]
    if "documentos" in json_data:
        return json_data["documentos"]
    raise ValueError(f"{etiqueta}: no contiene la lista 'documentos' necesaria para bootstrap pareado")


def _extraer_flores(json_data):
    fl = json_data.get("flores")
    if isinstance(fl, dict) and fl.get("sentencias"):
        return fl["sentencias"]
    return None


def _resumen_muestra(xs, punto_delta, bpb_a, bpb_b):
    if not xs:
        return {
            "n": 0,
            "bpb_a": bpb_a,
            "bpb_b": bpb_b,
            "punto": punto_delta,
            "media": None,
            "ic95": [None, None],
            "frac_replicas_delta_positivo": None,
        }
    return {
        "n": len(xs),
        "bpb_a": bpb_a,
        "bpb_b": bpb_b,
        "punto": punto_delta,
        "media": sum(xs) / len(xs),
        "ic95": [percentil(xs, 0.025), percentil(xs, 0.975)],
        "frac_replicas_delta_positivo": sum(1 for x in xs if x > 0) / len(xs),
    }


def _calcular_metricas_desde_sumas(sumas_est):
    """Calcula todas las métricas agregadas a partir de sumas por estrato (lang, source_set).

    Cada entrada de sumas_est es (tb, tby, rb, rby, nb, nby).
    """
    por_lang = {}
    for l in LANGS:
        tb = tby = 0.0
        for (el, _), vals in sumas_est.items():
            if el == l:
                tb += vals[0]
                tby += vals[1]
        por_lang[l] = (tb / tby) if tby else None

    metricas = {"ponderado": ponderado(por_lang) if all(por_lang[l] is not None for l in LANGS) else None}
    for l in LANGS:
        metricas[f"lang/{l}"] = por_lang[l]

    def _pond_sub(filtro_ss, idx_b, idx_by):
        vals_l = {}
        for l in LANGS:
            sb = sby = 0.0
            for (el, ess), vals in sumas_est.items():
                if el == l and (filtro_ss is None or ess == filtro_ss):
                    sb += vals[idx_b]
                    sby += vals[idx_by]
            if not sby:
                return None
            vals_l[l] = sb / sby
        return ponderado(vals_l)

    metricas["boletines_v0"] = _pond_sub("boletines_v0", 0, 1)
    metricas["persus_v1"] = _pond_sub("persus_v1", 0, 1)
    metricas["repeat_3gram"] = _pond_sub(None, 2, 3)
    metricas["novel_3gram"] = _pond_sub(None, 4, 5)
    metricas["boletines/repeat_3gram"] = _pond_sub("boletines_v0", 2, 3)
    metricas["boletines/novel_3gram"] = _pond_sub("boletines_v0", 4, 5)
    metricas["wiki/repeat_3gram"] = _pond_sub("persus_v1", 2, 3)
    metricas["wiki/novel_3gram"] = _pond_sub("persus_v1", 4, 5)
    return metricas


def comparar_jsons(data_a, data_b, replicates=5000, seed=20261228):
    """Bootstrap pareado estratificado por (lang, source_set) entre dos resultados JSON."""
    docs_a = {(d["lang"], d["id"]): d for d in _extraer_docs(data_a, "A")}
    docs_b = {(d["lang"], d["id"]): d for d in _extraer_docs(data_b, "B")}

    faltan_b = set(docs_a) - set(docs_b)
    faltan_a = set(docs_b) - set(docs_a)
    if faltan_a or faltan_b:
        raise ValueError(
            f"documentos sin pareja entre A y B: solo_en_A={len(faltan_b)}, solo_en_B={len(faltan_a)}"
        )

    estratos = defaultdict(list)
    for key in sorted(docs_a):
        d = docs_a[key]
        estratos[(d["lang"], d["source_set"])].append(key)

    datos = {}
    for est in sorted(estratos):
        keys = estratos[est]
        da = [docs_a[k] for k in keys]
        db = [docs_b[k] for k in keys]
        datos[est] = (
            len(keys),
            [float(d["bits"]) for d in da],
            [float(d["bytes"]) for d in da],
            [float(d["bits_repeat_3gram"]) for d in da],
            [float(d["bytes_repeat_3gram"]) for d in da],
            [float(d["bits_novel_3gram"]) for d in da],
            [float(d["bytes_novel_3gram"]) for d in da],
            [float(d["bits"]) for d in db],
            [float(d["bytes"]) for d in db],
            [float(d["bits_repeat_3gram"]) for d in db],
            [float(d["bytes_repeat_3gram"]) for d in db],
            [float(d["bits_novel_3gram"]) for d in db],
            [float(d["bytes_novel_3gram"]) for d in db],
        )

    def _sumar(indices):
        sa = {}
        sb = {}
        for est, tup in datos.items():
            idx = indices[est]
            _, ab, aby, arb, arby, anb, anby, bb, bby, brb, brby, bnb, bnby = tup
            sa[est] = (
                sum(ab[i] for i in idx),
                sum(aby[i] for i in idx),
                sum(arb[i] for i in idx),
                sum(arby[i] for i in idx),
                sum(anb[i] for i in idx),
                sum(anby[i] for i in idx),
            )
            sb[est] = (
                sum(bb[i] for i in idx),
                sum(bby[i] for i in idx),
                sum(brb[i] for i in idx),
                sum(brby[i] for i in idx),
                sum(bnb[i] for i in idx),
                sum(bnby[i] for i in idx),
            )
        return sa, sb

    idx_full = {est: range(tup[0]) for est, tup in datos.items()}
    sa_full, sb_full = _sumar(idx_full)
    m_a = _calcular_metricas_desde_sumas(sa_full)
    m_b = _calcular_metricas_desde_sumas(sb_full)

    claves_metricas = list(m_a.keys())
    deltas = {k: [] for k in claves_metricas}
    rng = random.Random(seed)
    for _ in range(replicates):
        idx = {est: [rng.randrange(tup[0]) for _ in range(tup[0])] for est, tup in datos.items()}
        sa_r, sb_r = _sumar(idx)
        ma_r = _calcular_metricas_desde_sumas(sa_r)
        mb_r = _calcular_metricas_desde_sumas(sb_r)
        for k in claves_metricas:
            va = ma_r[k]
            vb = mb_r[k]
            if va is not None and vb is not None:
                deltas[k].append(va - vb)

    metricas_out = {}
    for k in claves_metricas:
        va = m_a[k]
        vb = m_b[k]
        punto = (va - vb) if (va is not None and vb is not None) else None
        metricas_out[k] = _resumen_muestra(deltas[k], punto, va, vb)

    resultado = {
        "replicates": replicates,
        "seed": seed,
        "modelo_a": data_a.get("modelo"),
        "modelo_b": data_b.get("modelo"),
        "delta_def": "BPB_A - BPB_B (positivo: A peor)",
        "metricas": metricas_out,
    }

    # Bootstrap pareado para FLORES si está presente en ambos JSON
    fl_a_list = _extraer_flores(data_a)
    fl_b_list = _extraer_flores(data_b)
    if fl_a_list is not None and fl_b_list is not None:
        fl_a = {(s["lang"], s["id"]): s for s in fl_a_list}
        fl_b = {(s["lang"], s["id"]): s for s in fl_b_list}
        if set(fl_a) == set(fl_b):
            est_fl = defaultdict(list)
            for key in sorted(fl_a):
                est_fl[key[0]].append(key)
            datos_fl = {}
            for l in LANGS:
                keys = est_fl.get(l, [])
                if not keys:
                    continue
                datos_fl[l] = (
                    len(keys),
                    [float(fl_a[k]["bits"]) for k in keys],
                    [float(fl_a[k]["bytes"]) for k in keys],
                    [float(fl_b[k]["bits"]) for k in keys],
                    [float(fl_b[k]["bytes"]) for k in keys],
                )
            if set(datos_fl) == set(LANGS):
                fa_lang = {l: sum(datos_fl[l][1]) / sum(datos_fl[l][2]) for l in LANGS}
                fb_lang = {l: sum(datos_fl[l][3]) / sum(datos_fl[l][4]) for l in LANGS}
                fa_pond = ponderado(fa_lang)
                fb_pond = ponderado(fb_lang)
                fl_deltas_lang = {l: [] for l in LANGS}
                fl_deltas_pond = []
                rng_fl = random.Random(seed + 1)
                for _ in range(replicates):
                    la_r = {}
                    lb_r = {}
                    for l in LANGS:
                        n_k, ab, aby, bb, bby = datos_fl[l]
                        idx = [rng_fl.randrange(n_k) for _ in range(n_k)]
                        sa_by = sum(aby[i] for i in idx)
                        sb_by = sum(bby[i] for i in idx)
                        la_r[l] = sum(ab[i] for i in idx) / sa_by
                        lb_r[l] = sum(bb[i] for i in idx) / sb_by
                        fl_deltas_lang[l].append(la_r[l] - lb_r[l])
                    fl_deltas_pond.append(ponderado(la_r) - ponderado(lb_r))

                resultado["metricas"]["flores_ponderado"] = _resumen_muestra(
                    fl_deltas_pond, fa_pond - fb_pond, fa_pond, fb_pond
                )
                resultado["flores_por_lengua"] = {
                    l: _resumen_muestra(
                        fl_deltas_lang[l], fa_lang[l] - fb_lang[l], fa_lang[l], fb_lang[l]
                    )
                    for l in LANGS
                }
        else:
            resultado["flores_aviso"] = (
                f"sentencias FLORES sin pareja: solo_en_A={len(set(fl_a) - set(fl_b))}, "
                f"solo_en_B={len(set(fl_b) - set(fl_a))}"
            )

    return resultado


# ---------------------------------------------------------------- impresión
def _imprimir_resumen_examen(res):
    print("\n== Examen congelado (2×2 repetición 3-grama) ==")
    print(f"BPB ponderado: {res['bpb_ponderado']:.4f}" if res["bpb_ponderado"] is not None else "BPB ponderado: N/A")
    for l in LANGS:
        g = res["por_lengua"][l]
        if g["bpb"] is not None:
            print(f"  {l}: {g['bpb']:.4f} ({g['n_tokens']} tokens, {g['bytes']} bytes)")
    m3 = res["matriz_2x2"]
    print(f"repeat_3gram fracción bytes: {100 * (m3['repeat_frac_bytes'] or 0):.2f}%")
    print(f"  repeat_3gram BPB pond: {m3['repeat_3gram']['bpb_ponderado']:.4f}"
          if m3["repeat_3gram"]["bpb_ponderado"] is not None else "  repeat_3gram BPB pond: N/A")
    print(f"  novel_3gram  BPB pond: {m3['novel_3gram']['bpb_ponderado']:.4f}"
          if m3["novel_3gram"]["bpb_ponderado"] is not None else "  novel_3gram  BPB pond: N/A")
    for nombre, celda in m3["celdas_2x2"].items():
        bp = celda["bpb_ponderado"]
        print(f"  {nombre:26} BPB pond: {bp:.4f}" if bp is not None else f"  {nombre:26} BPB pond: N/A")


def _imprimir_audit_gguf(audit):
    print("\n== Auditoría GGUF / llama.cpp ==")
    print(f"  arquitecturas: {audit['architectures']} (model_type={audit['model_type']})")
    print(f"  native_hf={audit['native_hf']} | llama_cpp_registered={audit['llama_cpp_registered']}")
    print(f"  parámetros totales: {audit['total_params']:,}")
    if not audit["llama_cpp_registered"]:
        print(f"  BF16: {audit['bf16_mb']:.2f} MiB | fallback y GGUF est.: n/a (sin conversor GGUF)")
        return
    print(
        f"  TQ2_0 elegibles: {audit['tq2_0_eligible_params']:,} | "
        f"fallback Q4_0: {audit['tq2_0_fallback_q4_0_params']:,} "
        f"({audit['tq2_0_fallback_pct']:.2f}%)"
    )
    print(
        f"  BF16: {audit['bf16_mb']:.2f} MiB | "
        f"GGUF est.: {audit['gguf_est_mb']:.2f} MiB ({audit['gguf_est_bpw']:.3f} bpw)"
    )


def _imprimir_comparacion(comp):
    print(f"\n== Bootstrap pareado ({comp['replicates']} réplicas, seed={comp['seed']}) ==")
    print(comp["delta_def"])
    print(f"{'métrica':26} {'BPB_A':>8} {'BPB_B':>8} {'delta':>9} {'IC95':>21} {'frac d>0':>8}")
    for nombre, inf in comp["metricas"].items():
        if inf["punto"] is None or inf["ic95"][0] is None:
            continue
        print(
            f"{nombre:26} {inf['bpb_a']:8.4f} {inf['bpb_b']:8.4f} {inf['punto']:+9.4f} "
            f"[{inf['ic95'][0]:+8.4f}, {inf['ic95'][1]:+8.4f}] {inf['frac_replicas_delta_positivo']:8.3f}"
        )


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--modelo", default=None, help="carpeta local del checkpoint HF")
    ap.add_argument("--repo", default=None, help="raíz del repo parametro-golfo")
    ap.add_argument("--etiqueta", default=None,
                    help="nombre del modelo en el JSON, p. ej. repo@revision (default: nombre de la carpeta)")
    ap.add_argument("--max-len", type=int, default=CTX, help=f"ventana fija de evaluación (default: {CTX})")
    ap.add_argument("--prefix-token-id", type=int, default=PREFIX_TOKEN_ID)
    ap.add_argument("--dtype", choices=["auto", "fp16", "fp32", "bf16"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None, help="cuda o cpu (default: auto)")
    ap.add_argument("--limite-docs", type=int, default=None, help="limita docs/sentencias por lengua (pruebas)")
    ap.add_argument("--codigo-revisado", action="store_true",
                    help="autoriza ejecutar código propio (auto_map) tras revisión manual")
    ap.add_argument("--eval-flores", action="store_true", help="evalúa FLORES devtest")
    ap.add_argument("--flores-dir", default=None, help="carpeta local con FLORES devtest (sin red)")
    ap.add_argument("--flores-cache", default=None, help="cache_dir opcional para descarga HF de FLORES")
    ap.add_argument("--audit-gguf", default=None,
                    help="audita GGUF/llama.cpp sobre una carpeta de checkpoint sin evaluar BPB")
    ap.add_argument("--comparar-json", nargs=2, metavar=("A_JSON", "B_JSON"), default=None,
                    help="compara dos salidas JSON mediante bootstrap pareado estratificado")
    ap.add_argument("--replicates", type=int, default=5000, help="réplicas de bootstrap (default: 5000)")
    ap.add_argument("--seed", type=int, default=20261228, help="semilla de bootstrap (default: 20261228)")
    ap.add_argument("--salida", default=None, help="ruta JSON de salida")
    args = ap.parse_args()

    # Modo D: comparación bootstrap pareado entre dos JSON
    if args.comparar_json:
        pa, pb = Path(args.comparar_json[0]), Path(args.comparar_json[1])
        data_a = json.loads(pa.read_text(encoding="utf-8"))
        data_b = json.loads(pb.read_text(encoding="utf-8"))
        comp = comparar_jsons(data_a, data_b, replicates=args.replicates, seed=args.seed)
        _imprimir_comparacion(comp)
        if args.salida:
            out_path = Path(args.salida)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(comp, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"\nJSON guardado en {args.salida}")
        return

    # Modo C independiente
    if args.audit_gguf and not args.modelo:
        audit = audit_gguf_deployability(args.audit_gguf)
        _imprimir_audit_gguf(audit)
        if args.salida:
            out_path = Path(args.salida)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"gguf_audit": audit}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"\nJSON guardado en {args.salida}")
        return

    if not args.modelo or not args.repo:
        ap.error("se requieren --modelo y --repo (o usa --audit-gguf / --comparar-json)")

    if args.max_len != CTX:
        print(
            f"AVISO: max_seq_len={args.max_len} != {CTX}. Las ventanas NO son comparables "
            "con la regla estricta de 1.000 tokens (PR #99 / Issue #31).",
            file=sys.stderr,
            flush=True,
        )

    # Inspección de seguridad ANTES de importar/cargar nada del checkpoint ni del entorno
    try:
        verificar_seguridad_modelo(args.modelo, codigo_revisado=args.codigo_revisado)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"ERROR de seguridad: {exc}")

    _exigir_contexto_core()

    # Auditoría GGUF siempre incluida cuando se pasa --modelo
    gguf_audit = audit_gguf_deployability(args.modelo)
    _imprimir_audit_gguf(gguf_audit)

    from tokenizers import Tokenizer

    repo = Path(args.repo)
    frozen = cargar_manifiesto(repo)
    tok = Tokenizer.from_file(str(repo / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"))
    byte_len = tabla_bytes_token(tok)

    device = args.device or ("cuda" if _hay_cuda() else "cpu")
    print(f"\ncargando modelo desde {args.modelo} en {device} (dtype={args.dtype}) ...", flush=True)
    model, con_codigo = cargar_modelo(
        args.modelo, device=device, dtype_str=args.dtype, codigo_revisado=args.codigo_revisado
    )
    model_max_len = _resolver_max_len_modelo(model.config)
    if model_max_len is not None and model_max_len < args.max_len:
        raise ValueError(
            f"el modelo solo admite max_len={model_max_len}, menor que --max-len={args.max_len}"
        )

    print(
        f"evaluando con max_seq_len={args.max_len} (modelo={model_max_len}), "
        f"prefix_token_id={args.prefix_token_id}, trust_remote_code={con_codigo}",
        flush=True,
    )

    examen = evaluar_examen_2x2(
        model=model,
        repo=repo,
        tok=tok,
        byte_len=byte_len,
        max_len=args.max_len,
        prefix_token_id=args.prefix_token_id,
        batch_size=args.batch_size,
        device=device,
        limite_docs=args.limite_docs,
    )
    _imprimir_resumen_examen(examen)

    salida = {
        "modelo": args.etiqueta or Path(args.modelo).resolve().name,
        "version_examen": frozen.get("version"),
        "max_seq_len": args.max_len,
        "model_max_len": model_max_len,
        "prefix_token_id": args.prefix_token_id,
        "dtype": args.dtype,
        "trust_remote_code": con_codigo,
        "limite_docs": args.limite_docs,
        "examen": examen,
        "gguf_audit": gguf_audit,
    }

    if args.eval_flores or args.flores_dir:
        flores = evaluar_flores(
            model=model,
            tok=tok,
            byte_len=byte_len,
            flores_dir=args.flores_dir,
            flores_cache=args.flores_cache,
            max_len=args.max_len,
            prefix_token_id=args.prefix_token_id,
            batch_size=args.batch_size,
            device=device,
            limite_docs=args.limite_docs,
        )
        salida["flores"] = flores
        if flores["bpb_ponderado"] is not None:
            print(f"FLORES ({flores['fuente']['version']}) BPB ponderado: {flores['bpb_ponderado']:.4f}")

    if args.salida:
        out_path = Path(args.salida)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(salida, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nJSON guardado en {args.salida}")


if __name__ == "__main__":
    main()
