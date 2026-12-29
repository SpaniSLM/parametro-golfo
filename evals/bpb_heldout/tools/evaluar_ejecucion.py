#!/usr/bin/env python3
"""Evalúa automáticamente los cinco checkpoints de una ejecución sobre el examen BPB v1.2.

Lanza ``lm_eval`` con ``prefix_token_id=1`` (en formato JSON para soportar cualquier ruta) en
subcarpetas separadas (``ck_010`` .. ``ck_100``), valida el tokenizador oficial antes de empezar,
permite reanudar verificando la identidad del checkpoint, usa carpetas temporales en ``--forzar``
para no destruir resultados previos si falla la nueva evaluación, comprueba cada resultado con
``bpb_ponderado.validar_bpb()`` y genera ``evolucion_bpb.json`` y ``tabla_bpb.md``.

La estructura de salida (``<salida>/ck_010/results_*.json`` .. ``ck_100/results_*.json``) es
directamente compatible con ``bpb_ponderado.py``, ``comparar_rankings.py`` y los envíos del
leaderboard.

Ejemplos desde la raíz del repositorio:
  python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/baseline/minigolfo/base-s101
  python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/baseline/minigolfo/base-s101 --dry-run
  python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/mi-run --salida resultados/eval-mi-run --log-samples
  python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/mi-run --salida resultados/eval-mi-run --solo-resumen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal, DecimalException, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Callable

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from bpb_ponderado import MANIFEST, PESOS, validar_bpb  # noqa: E402

EVAL_ROOT = TOOLS_DIR.parent
ROOT = EVAL_ROOT.parent.parent
TASKS_DIR = EVAL_ROOT / "tasks"
TOKENIZADOR_OFICIAL = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"

CORTES = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
VOCAB_OFICIAL = 16384
CLAVES_PERMITIDAS_EXTRA = frozenset({
    "attn_implementation",
    "device_map_option",
    "dtype",
    "low_cpu_mem_usage",
    "max_cpu_memory",
    "max_memory_per_gpu",
    "offload_folder",
    "parallelize",
    "trust_remote_code",
})
CLAVES_BOOL_EXTRA = frozenset({"trust_remote_code", "parallelize", "low_cpu_mem_usage"})
CLAVES_PIPELINE_TOK = ("normalizer", "pre_tokenizer", "post_processor", "decoder", "padding", "truncation")
CLAVES_ADDED_TOK = ("id", "content", "single_word", "lstrip", "rstrip", "normalized", "special")
PESOS_DEC = {lang: Decimal(str(peso)) for lang, peso in PESOS.items()}


def _tiene_caracteres_control(texto: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 for c in texto)


def _es_enlace_o_junction(ruta: Path) -> bool:
    if ruta.is_symlink():
        return True
    is_junction = getattr(ruta, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _verificar_ruta_segura(ruta: Path, contenedor: Path | None = None) -> None:
    """Rechaza enlaces simbólicos / junctions y verifica contención en el directorio esperado."""
    if _es_enlace_o_junction(ruta):
        raise ValueError(f"Se rechaza enlace simbólico o junction por seguridad: {ruta}")
    if contenedor is not None:
        base = contenedor.resolve()
        if ruta.exists() and not ruta.resolve().is_relative_to(base):
            raise ValueError(f"La ruta {ruta} apunta fuera de {base}.")
        for padre in ruta.parents:
            if padre == contenedor or padre == base:
                break
            if _es_enlace_o_junction(padre):
                raise ValueError(f"Se rechaza enlace simbólico o junction en la ruta: {padre}")


def _es_fichero_eval(fichero: Path) -> bool:
    nombre = fichero.name
    return (nombre.startswith("results_") and nombre.endswith(".json")) or (
        nombre.startswith("samples_") and nombre.endswith(".jsonl")
    )


def _verificar_destino_eval_seguro(dir_corte: Path) -> None:
    """Rechaza sobrescribir directorios que contengan archivos ajenos a lm-eval (p. ej. checkpoints)."""
    if not dir_corte.exists():
        return
    if not dir_corte.is_dir():
        raise ValueError(f"{dir_corte} ya existe y no es una carpeta.")
    ajenos = [
        p.name
        for p in dir_corte.rglob("*")
        if _es_enlace_o_junction(p) or (p.is_file() and not _es_fichero_eval(p))
    ]
    if ajenos:
        muestra = ", ".join(sorted(set(ajenos))[:5])
        raise ValueError(
            f"{dir_corte} contiene archivos ajenos a lm-eval ({muestra}); "
            "no se sobrescribe para evitar pérdida de checkpoints u otros datos."
        )


def _escribir_atomico(ruta: Path, contenido: str) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=ruta.parent, prefix=f".{ruta.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(contenido)
        os.replace(tmp_path, ruta)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _fmt_es(valor: Decimal) -> str:
    try:
        redondeado = valor.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN)
    except DecimalException as exc:
        raise ValueError(f"No se pudo formatear el valor BPB {valor!r}: {exc}") from exc
    return f"{redondeado:.4f}".replace(".", ",")


def _texto_token_especial(valor: Any) -> str | None:
    if valor is None:
        return None
    if isinstance(valor, str):
        return valor
    if isinstance(valor, dict) and isinstance(valor.get("content"), str):
        return valor["content"]
    return "__invalido__"


def cargar_firma_tokenizador(ruta: Path = TOKENIZADOR_OFICIAL) -> dict[str, Any]:
    """Extrae la firma semántica completa de tokenizer.json (insensible al reformateo JSON)."""
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encuentra el tokenizador: {ruta}")
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"No se pudo leer {ruta}: {exc}") from exc
    if not isinstance(datos, dict) or not isinstance(datos.get("model"), dict):
        raise ValueError(f"{ruta}: formato de tokenizer.json inválido.")

    added = datos.get("added_tokens", [])
    if not isinstance(added, list) or not all(isinstance(tok, dict) for tok in added):
        raise ValueError(f"{ruta}: 'added_tokens' debe ser una lista de objetos.")
    especiales = sorted(
        ({k: tok.get(k) for k in CLAVES_ADDED_TOK} for tok in added),
        key=lambda t: (t["id"] is None, t["id"] if isinstance(t["id"], int) else -1),
    )
    return {
        "model": datos["model"],
        "pipeline": {k: datos.get(k) for k in CLAVES_PIPELINE_TOK},
        "added_tokens": especiales,
    }


def _validar_metadatos_hf_tokenizador(carpeta: Path) -> None:
    """Comprueba tokenizer_config.json y special_tokens_map.json si existen."""
    tok_cfg_path = carpeta / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            tc = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{carpeta.name}: tokenizer_config.json inválido ({exc}).") from exc
        if not isinstance(tc, dict):
            raise ValueError(f"{carpeta.name}: tokenizer_config.json debe ser un objeto JSON.")
        if _texto_token_especial(tc.get("bos_token")) not in (None, "<bos>"):
            raise ValueError(f"{carpeta.name}: bos_token en tokenizer_config.json no es '<bos>'.")
        if _texto_token_especial(tc.get("eos_token")) not in (None, "<eos>"):
            raise ValueError(f"{carpeta.name}: eos_token en tokenizer_config.json no es '<eos>'.")
        for clave in ("add_prefix_space", "add_bos_token", "add_eos_token", "clean_up_tokenization_spaces"):
            if tc.get(clave) not in (None, False):
                raise ValueError(
                    f"{carpeta.name}: {clave}={tc.get(clave)!r} en tokenizer_config.json altera la tokenización oficial."
                )
        for clave in ("unk_token", "pad_token"):
            if tc.get(clave) is not None:
                raise ValueError(
                    f"{carpeta.name}: {clave}={tc.get(clave)!r} no existe en el tokenizador oficial."
                )
        for clave in ("additional_special_tokens", "extra_special_tokens"):
            val = tc.get(clave)
            if val not in (None, [], {}):
                raise ValueError(
                    f"{carpeta.name}: {clave}={val!r} en tokenizer_config.json no existe en el tokenizador oficial."
                )
        if tc.get("tokenizer_class") not in (None, "PreTrainedTokenizerFast"):
            raise ValueError(
                f"{carpeta.name}: tokenizer_class={tc.get('tokenizer_class')!r}, se esperaba 'PreTrainedTokenizerFast'."
            )
        for clave in ("fast_tokenizer_files", "tokenizer_file", "vocab_file", "merges_file", "auto_map"):
            if tc.get(clave) is not None:
                raise ValueError(
                    f"{carpeta.name}: {clave} en tokenizer_config.json puede sustituir el tokenizador oficial."
                )
        dec = tc.get("added_tokens_decoder")
        if dec is not None:
            if not isinstance(dec, dict):
                raise ValueError(f"{carpeta.name}: added_tokens_decoder inválido en tokenizer_config.json.")
            esperados = {"0": "<bos>", "1": "<eos>"}
            actuales = {str(k): _texto_token_especial(v) for k, v in dec.items()}
            if actuales != esperados:
                raise ValueError(
                    f"{carpeta.name}: added_tokens_decoder {actuales} no coincide con {esperados}."
                )

    stm_path = carpeta / "special_tokens_map.json"
    if stm_path.is_file():
        try:
            stm = json.loads(stm_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{carpeta.name}: special_tokens_map.json inválido ({exc}).") from exc
        if not isinstance(stm, dict):
            raise ValueError(f"{carpeta.name}: special_tokens_map.json debe ser un objeto JSON.")
        if _texto_token_especial(stm.get("bos_token")) not in (None, "<bos>"):
            raise ValueError(f"{carpeta.name}: bos_token en special_tokens_map.json no es '<bos>'.")
        if _texto_token_especial(stm.get("eos_token")) not in (None, "<eos>"):
            raise ValueError(f"{carpeta.name}: eos_token en special_tokens_map.json no es '<eos>'.")
        for clave in ("unk_token", "pad_token", "additional_special_tokens"):
            val = stm.get(clave)
            if val not in (None, []):
                raise ValueError(
                    f"{carpeta.name}: {clave}={val!r} en special_tokens_map.json no existe en el tokenizador oficial."
                )


def _ficheros_pesos(carpeta: Path) -> list[Path]:
    return sorted(
        list(carpeta.glob("*.safetensors"))
        + list(carpeta.glob("*.bin"))
        + [
            p
            for p in (carpeta / "model.safetensors.index.json", carpeta / "pytorch_model.bin.index.json")
            if p.is_file()
        ]
    )


def validar_checkpoint(carpeta: Path, firma_oficial: dict[str, Any]) -> None:
    """Comprueba estructura mínima, config.json, pesos y equivalencia exacta con el tokenizador oficial."""
    if not carpeta.is_dir():
        raise ValueError(f"Falta la carpeta del checkpoint: {carpeta}")

    ruta_str = str(carpeta.resolve())
    if _tiene_caracteres_control(ruta_str):
        raise ValueError(
            f"La ruta del checkpoint contiene caracteres de control incompatibles con lm-eval: {ruta_str!r}"
        )

    cfg_path = carpeta / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"{carpeta.name}: falta config.json.")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{carpeta.name}: config.json inválido ({exc}).") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"{carpeta.name}: config.json debe ser un objeto JSON.")
    if "vocab_size" in cfg and cfg["vocab_size"] != VOCAB_OFICIAL:
        raise ValueError(
            f"{carpeta.name}: vocab_size={cfg['vocab_size']}, se esperaba {VOCAB_OFICIAL}."
        )
    if cfg.get("bos_token_id") not in (None, 0):
        raise ValueError(f"{carpeta.name}: bos_token_id={cfg['bos_token_id']}, se esperaba 0.")
    if cfg.get("eos_token_id") not in (None, 1):
        raise ValueError(f"{carpeta.name}: eos_token_id={cfg['eos_token_id']}, se esperaba 1.")

    if not _ficheros_pesos(carpeta):
        raise ValueError(f"{carpeta.name}: no se encontraron ficheros de pesos (.safetensors o .bin).")

    tok_path = carpeta / "tokenizer.json"
    if not tok_path.is_file():
        raise ValueError(f"{carpeta.name}: falta tokenizer.json.")
    firma = cargar_firma_tokenizador(tok_path)
    if firma["model"] != firma_oficial["model"] or firma["pipeline"] != firma_oficial["pipeline"]:
        raise ValueError(f"{carpeta.name}: tokenizer.json no coincide con el tokenizador oficial.")
    if firma["added_tokens"] != firma_oficial["added_tokens"]:
        raise ValueError(
            f"{carpeta.name}: added_tokens de tokenizer.json no coinciden con los oficiales."
        )
    _validar_metadatos_hf_tokenizador(carpeta)


def huella_checkpoint(carpeta: Path) -> str:
    """Calcula una huella ligera y estable del checkpoint (config, tokenizador y tamaños/fechas de pesos)."""
    h = hashlib.sha256()
    for nombre in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = carpeta / nombre
        if p.is_file():
            h.update(nombre.encode("utf-8"))
            h.update(hashlib.sha256(p.read_bytes()).digest())
    for p in _ficheros_pesos(carpeta):
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()


def parsear_model_args_extra(extra: str | None) -> dict[str, Any]:
    """Valida --model-args-extra frente a una lista blanca segura de opciones de ejecución."""
    if not extra:
        return {}
    if _tiene_caracteres_control(extra):
        raise ValueError("--model-args-extra contiene caracteres de control.")
    resultado: dict[str, Any] = {}
    for item in extra.split(","):
        trozo = item.strip()
        if not trozo or "=" not in trozo:
            raise ValueError(f"--model-args-extra inválido ({item!r}): usa pares clave=valor separados por comas.")
        clave, valor = trozo.split("=", 1)
        clave = clave.strip()
        valor = valor.strip()
        if not clave or not valor or any(c.isspace() for c in clave):
            raise ValueError(f"--model-args-extra inválido ({item!r}): clave o valor vacíos.")
        clave_low = clave.lower()
        if clave_low not in CLAVES_PERMITIDAS_EXTRA:
            permitidas = ", ".join(sorted(CLAVES_PERMITIDAS_EXTRA))
            raise ValueError(
                f"Argumento no permitido en --model-args-extra: '{clave}'. "
                f"Solo se admiten opciones de ejecución: {permitidas}."
            )
        if clave_low in resultado:
            raise ValueError(f"Argumento repetido en --model-args-extra: '{clave}'.")
        if clave_low in CLAVES_BOOL_EXTRA:
            low = valor.lower()
            if low == "true":
                resultado[clave_low] = True
            elif low == "false":
                resultado[clave_low] = False
            else:
                raise ValueError(f"'{clave}' debe ser true o false, se recibió {valor!r}.")
        else:
            resultado[clave_low] = valor
    return resultado


def construir_model_args(ruta_modelo: Path, extra: str | None = None) -> str:
    """Construye --model_args en JSON con prefix_token_id=1 entero (soporta comas y comillas en rutas)."""
    ruta_str = str(ruta_modelo.resolve())
    if _tiene_caracteres_control(ruta_str):
        raise ValueError(f"Ruta incompatible con --model_args de lm-eval: {ruta_str!r}")
    args_dict: dict[str, Any] = {
        "pretrained": ruta_str,
        "prefix_token_id": 1,
    }
    args_dict.update(parsear_model_args_extra(extra))
    return json.dumps(args_dict, ensure_ascii=False, separators=(",", ":"))


def construir_comando(
    ruta_modelo: Path,
    dir_corte: Path,
    *,
    batch_size: str = "auto",
    model_args_extra: str | None = None,
    log_samples: bool = False,
    device: str | None = None,
    python_exe: str = sys.executable,
    tasks_dir: Path = TASKS_DIR,
) -> list[str]:
    """Construye la invocación oficial de lm_eval para un checkpoint concreto."""
    model_args = construir_model_args(ruta_modelo, model_args_extra)
    cmd = [
        python_exe,
        "-X", "utf8",  # lm-eval imprime símbolos Unicode en la tabla de resultados.
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        model_args,
        "--tasks",
        "spanislm_bpb_heldout",
        "--include_path",
        str(tasks_dir),
        "--batch_size",
        str(batch_size),
        "--output_path",
        str(dir_corte),
    ]
    if device:
        cmd.extend(["--device", device])
    if log_samples:
        cmd.append("--log_samples")
    return cmd


def _parsear_model_args_registrados(model_args: Any) -> dict[str, Any] | None:
    """Normaliza config.model_args de lm-eval (dict, JSON o 'k=v,...') a un diccionario."""
    if isinstance(model_args, dict):
        return dict(model_args)
    if isinstance(model_args, str):
        texto = model_args.strip()
        if texto.startswith("{"):
            try:
                parsed = json.loads(texto)
            except ValueError:
                return None
            return parsed if isinstance(parsed, dict) else None
        out: dict[str, Any] = {}
        for campo in texto.split(","):
            trozo = campo.strip()
            if not trozo:
                continue
            k, sep, v = trozo.partition("=")
            if not sep:
                return None
            out[k.strip()] = v.strip()
        return out
    return None


def _normalizar_valor_extra(clave: str, valor: Any) -> Any:
    if clave in CLAVES_BOOL_EXTRA:
        if isinstance(valor, bool):
            return valor
        if isinstance(valor, str):
            low = valor.strip().lower()
            if low == "true":
                return True
            if low == "false":
                return False
    return valor


def validar_muestras_corte(dir_corte: Path, frozen: dict[str, Any]) -> None:
    """Comprueba que existen los 4 JSONL de muestras válidos y con doc_id únicos."""
    for lang in PESOS:
        tarea = f"spanislm_bpb_{lang}"
        esperado = frozen["languages"][lang]["n_docs"]
        hallados = sorted(dir_corte.rglob(f"samples_{tarea}_*.jsonl"))
        if len(hallados) != 1:
            raise ValueError(
                f"{dir_corte}: se esperaba 1 fichero de muestras para {tarea} y hay {len(hallados)}. "
                "Vuelve a evaluar con --log-samples --forzar."
            )
        try:
            lineas = [l for l in hallados[0].read_text(encoding="utf-8").splitlines() if l.strip()]
        except OSError as exc:
            raise ValueError(f"No se pudo leer {hallados[0]}: {exc}") from exc
        if len(lineas) != esperado:
            raise ValueError(
                f"{hallados[0]}: se esperaban {esperado} muestras para {tarea}, se leyeron {len(lineas)}."
            )
        doc_ids: set[int] = set()
        for num, linea in enumerate(lineas, 1):
            try:
                reg = json.loads(linea)
            except ValueError as exc:
                raise ValueError(f"{hallados[0]}, línea {num}: JSON inválido ({exc}).") from exc
            if not isinstance(reg, dict) or type(reg.get("doc_id")) is not int:
                raise ValueError(f"{hallados[0]}, línea {num}: falta un 'doc_id' entero válido.")
            doc_id = reg["doc_id"]
            if doc_id in doc_ids:
                raise ValueError(f"{hallados[0]}, línea {num}: doc_id duplicado ({doc_id}).")
            doc_ids.add(doc_id)
        if doc_ids != set(range(esperado)):
            raise ValueError(
                f"{hallados[0]}: los doc_id de {tarea} deben cubrir exactamente 0..{esperado - 1}."
            )


def _ruta_meta_corte(salida: Path, corte: str) -> Path:
    return salida / f".meta_{corte}.json"


def leer_resultado_corte(
    dir_corte: Path,
    frozen: dict[str, Any],
    *,
    ruta_modelo_esperada: Path | None = None,
    meta_esperada: dict[str, Any] | None = None,
    ruta_meta: Path | None = None,
    exigir_meta: bool = False,
    exigir_muestras: bool = False,
) -> tuple[Path, dict[str, Decimal]] | None:
    """Busca y valida el único results_*.json dentro de dir_corte; devuelve None si no hay ninguno."""
    if not dir_corte.exists():
        return None
    hallados = sorted(dir_corte.rglob("results_*.json"))
    if not hallados:
        return None
    if len(hallados) > 1:
        raise ValueError(
            f"{dir_corte}: hay {len(hallados)} ficheros results_*.json. "
            "Limpia la carpeta o usa --forzar."
        )
    ruta_json = hallados[0]
    try:
        datos = json.loads(ruta_json.read_text(encoding="utf-8"), parse_float=Decimal)
        bpb = validar_bpb(datos, frozen)
    except (OSError, ValueError, DecimalException, OverflowError) as exc:
        raise ValueError(
            f"{ruta_json}: resultado inválido ({exc}). Limpia la carpeta o usa --forzar."
        ) from exc

    if ruta_modelo_esperada is not None:
        ma = _parsear_model_args_registrados(datos.get("config", {}).get("model_args"))
        pretrained = ma.get("pretrained") if isinstance(ma, dict) else None
        if not isinstance(pretrained, str) or Path(pretrained).resolve() != ruta_modelo_esperada.resolve():
            raise ValueError(
                f"{ruta_json}: el resultado corresponde a pretrained={pretrained!r}, no a "
                f"{str(ruta_modelo_esperada.resolve())!r}. Usa otra --salida, --forzar o --solo-resumen."
            )
        assert isinstance(ma, dict)
        extras_reg: dict[str, Any] = {}
        claves_vistas: set[str] = set()
        for k, v in ma.items():
            kl = k.lower()
            if kl in claves_vistas:
                raise ValueError(
                    f"{ruta_json}: clave duplicada en config.model_args ({k!r}). Usa --forzar."
                )
            claves_vistas.add(kl)
            if kl not in ("pretrained", "prefix_token_id"):
                extras_reg[kl] = _normalizar_valor_extra(kl, v)
        extras_esp = (meta_esperada or {}).get("model_args_extra", {})
        no_permitidos = sorted(k for k in extras_reg if k not in CLAVES_PERMITIDAS_EXTRA)
        if no_permitidos:
            raise ValueError(
                f"{ruta_json}: model_args contiene argumentos no permitidos ({', '.join(no_permitidos)}). "
                "Usa --forzar o --solo-resumen."
            )
        if extras_reg != extras_esp:
            raise ValueError(
                f"{ruta_json}: los argumentos efectivos {extras_reg} no coinciden con los solicitados {extras_esp}. "
                "Usa --forzar o una nueva --salida."
            )

    if meta_esperada is not None and ruta_meta is not None:
        if not ruta_meta.is_file():
            if exigir_meta:
                raise ValueError(
                    f"{dir_corte}: falta el fichero de identidad {ruta_meta.name} para verificar el checkpoint. "
                    "Usa --forzar para re-evaluar o --solo-resumen si son resultados externos."
                )
        else:
            try:
                guardada = json.loads(ruta_meta.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(
                    f"{ruta_meta}: metadatos de corte corruptos ({exc}). Usa --forzar."
                ) from exc
            if not isinstance(guardada, dict):
                raise ValueError(f"{ruta_meta}: metadatos de corte inválidos (se esperaba un objeto JSON). Usa --forzar.")
            for clave in ("huella_checkpoint", "model_args_extra", "pretrained"):
                if guardada.get(clave) != meta_esperada.get(clave):
                    raise ValueError(
                        f"{dir_corte}: el checkpoint o los argumentos cambiaron ({clave}) respecto a la "
                        "evaluación guardada. Usa --forzar o una nueva --salida."
                    )

    if exigir_muestras:
        validar_muestras_corte(dir_corte, frozen)

    try:
        bpb_dec = {lang: Decimal(str(bpb[lang])) for lang in PESOS}
        for val in bpb_dec.values():
            _fmt_es(val)
    except (ValueError, DecimalException, OverflowError) as exc:
        raise ValueError(f"{ruta_json}: BPB fuera de rango ({exc}).") from exc
    return ruta_json, bpb_dec


def _reemplazar_directorio_seguro(origen_tmp: Path, destino: Path, salida: Path) -> None:
    """Sustituye destino por origen_tmp sin perder el resultado previo si ocurre un fallo."""
    _verificar_ruta_segura(destino, salida)
    respaldo: Path | None = None
    if destino.exists():
        respaldo = Path(tempfile.mkdtemp(dir=salida, prefix=f".bak_{destino.name}_"))
        respaldo.rmdir()
        os.replace(destino, respaldo)
    try:
        os.replace(origen_tmp, destino)
    except Exception:
        if respaldo is not None and respaldo.exists() and not destino.exists():
            os.replace(respaldo, destino)
        raise
    else:
        if respaldo is not None and respaldo.exists():
            shutil.rmtree(respaldo)


def _invalidar_resumenes(salida: Path) -> None:
    for nombre in ("evolucion_bpb.json", "tabla_bpb.md"):
        p = salida / nombre
        if p.exists() and not _es_enlace_o_junction(p):
            p.unlink()


def calcular_ponderado(bpb: dict[str, Decimal]) -> Decimal:
    return sum((PESOS_DEC[lang] * bpb[lang] for lang in PESOS), Decimal(0))


def formatear_tabla(filas: list[dict[str, Any]]) -> str:
    """Genera una tabla Markdown lista para pegar en la PR (redondeo decimal exacto ROUND_HALF_EVEN)."""
    tiene_tokens = any(f.get("tokens") is not None for f in filas)
    if tiene_tokens:
        cabecera = "| Corte | Tokens | ES | CA | GL | EU | Ponderado |\n|---|---:|:---:|:---:|:---:|:---:|:---:|"
    else:
        cabecera = "| Corte | ES | CA | GL | EU | Ponderado |\n|---|:---:|:---:|:---:|:---:|:---:|"
    lineas = [cabecera]
    for fila in filas:
        es_final = fila["corte"] == "ck_100"
        wrap = (lambda s: f"**{s}**") if es_final else (lambda s: s)
        valores = [wrap(_fmt_es(Decimal(fila[k]))) for k in ("es", "ca", "gl", "eu", "ponderado")]
        if tiene_tokens:
            tok = fila.get("tokens")
            tok_txt = f"{tok:,}".replace(",", ".") if tok is not None else "—"
            lineas.append(f"| {wrap(fila['corte'])} | {wrap(tok_txt)} | " + " | ".join(valores) + " |")
        else:
            lineas.append(f"| {wrap(fila['corte'])} | " + " | ".join(valores) + " |")
    return "\n".join(lineas) + "\n"


def normalizar_cortes(cortes: list[str] | None) -> tuple[str, ...]:
    if not cortes:
        return CORTES
    desconocidos = [c for c in cortes if c not in CORTES]
    if desconocidos:
        raise ValueError(f"Cortes desconocidos: {', '.join(desconocidos)}. Usa: {', '.join(CORTES)}.")
    if len(set(cortes)) != len(cortes):
        raise ValueError("Hay cortes repetidos en --cortes.")
    seleccion = set(cortes)
    return tuple(c for c in CORTES if c in seleccion)


def _leer_tokens_resumen(run_dir: Path) -> tuple[dict[str, int], dict[str, Any]]:
    """Extrae metadatos opcionales de resumen.json (sin inventar tokens intermedios)."""
    ruta = run_dir / "resumen.json"
    if not ruta.is_file():
        return {}, {}
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}
    if not isinstance(datos, dict):
        return {}, {}
    tokens: dict[str, int] = {}
    if isinstance(datos.get("tokens"), int) and not isinstance(datos.get("tokens"), bool) and datos["tokens"] > 0:
        tokens["ck_100"] = datos["tokens"]
    meta = {
        k: datos[k]
        for k in ("etapa", "variante", "semilla", "parcial", "parametros", "tokens", "flops_6nd")
        if k in datos
    }
    return tokens, meta


def evaluar_ejecucion(
    run_dir: Path,
    salida: Path,
    *,
    cortes: tuple[str, ...] = CORTES,
    batch_size: str = "auto",
    model_args_extra: str | None = None,
    log_samples: bool = False,
    device: str | None = None,
    forzar: bool = False,
    dry_run: bool = False,
    solo_resumen: bool = False,
    manifest_path: Path = MANIFEST,
    tokenizador_oficial: Path = TOKENIZADOR_OFICIAL,
    tasks_dir: Path = TASKS_DIR,
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Ejecuta (o resume) la evaluación oficial de los checkpoints de una ejecución."""
    if forzar and solo_resumen:
        raise ValueError("No se pueden combinar --forzar y --solo-resumen.")
    if dry_run and solo_resumen:
        raise ValueError("No se pueden combinar --dry-run y --solo-resumen.")

    extra_validado = parsear_model_args_extra(model_args_extra)
    _verificar_ruta_segura(salida)
    run_dir_res = run_dir.resolve()
    salida_res = salida.resolve()

    if not solo_resumen and not run_dir_res.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de ejecución: {run_dir_res}")

    # Evita cualquier solapamiento destructivo entre --salida y los cinco checkpoints de run_dir.
    if not solo_resumen:
        if salida_res == run_dir_res:
            raise ValueError(
                "--salida no puede coincidir con la carpeta de entrenamiento (sobrescribiría los checkpoints). "
                "Usa una subcarpeta distinta (p. ej. <run>/eval_bpb o resultados/eval-NOMBRE)."
            )
        for ck_nombre in CORTES:
            ck_res = (run_dir_res / ck_nombre).resolve()
            if salida_res == ck_res or salida_res.is_relative_to(ck_res) or ck_res.is_relative_to(salida_res):
                raise ValueError(
                    f"--salida ({salida_res}) se solapa con el checkpoint {ck_nombre} ({ck_res}). "
                    "Elige otra carpeta de salida."
                )
            for corte in cortes:
                dest_res = (salida_res / corte).resolve()
                if dest_res == ck_res or dest_res.is_relative_to(ck_res) or ck_res.is_relative_to(dest_res):
                    raise ValueError(
                        f"--salida/{corte} ({dest_res}) se solapa con el checkpoint {ck_nombre} ({ck_res}). "
                        "Elige otra carpeta de salida."
                    )

    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Validación previa de todos los checkpoints y rutas antes de lanzar ninguna evaluación GPU.
    huellas: dict[str, str] = {}
    if not solo_resumen:
        firma_oficial = cargar_firma_tokenizador(tokenizador_oficial)
        for corte in cortes:
            ruta_ck = run_dir_res / corte
            validar_checkpoint(ruta_ck, firma_oficial)
            huellas[corte] = huella_checkpoint(ruta_ck)

    for corte in cortes:
        dir_c = salida / corte
        _verificar_ruta_segura(dir_c, salida)
        if not solo_resumen:
            _verificar_destino_eval_seguro(dir_c)

    tokens_por_corte, meta_run = _leer_tokens_resumen(run_dir_res)
    avisos: list[str] = []
    if meta_run.get("parcial"):
        avisos.append("resumen.json indica una ejecución parcial (--pasos); no sirve como puntuación oficial.")

    filas: list[dict[str, Any]] = []
    comandos: list[dict[str, Any]] = []
    resumenes_invalidados = False

    for corte in cortes:
        dir_corte = salida_res / corte
        ruta_modelo = run_dir_res / corte
        meta_esperada = (
            None
            if solo_resumen
            else {
                "corte": corte,
                "pretrained": str(ruta_modelo.resolve()),
                "huella_checkpoint": huellas[corte],
                "model_args_extra": extra_validado,
                "log_samples": bool(log_samples),
            }
        )
        ruta_meta = _ruta_meta_corte(salida_res, corte)

        existente = (
            None
            if forzar
            else leer_resultado_corte(
                dir_corte,
                frozen,
                ruta_modelo_esperada=None if solo_resumen else ruta_modelo,
                meta_esperada=meta_esperada,
                ruta_meta=ruta_meta,
                exigir_meta=not solo_resumen,
                exigir_muestras=log_samples,
            )
        )

        if existente is not None:
            ruta_json, bpb = existente
            reutilizado = True
            if dry_run:
                comandos.append({"corte": corte, "accion": "reutilizar", "resultado_json": str(ruta_json)})
                continue
        else:
            if solo_resumen:
                raise ValueError(f"{corte}: no se encontró ningún results_*.json en {dir_corte}.")
            cmd = construir_comando(
                ruta_modelo,
                dir_corte,
                batch_size=batch_size,
                model_args_extra=model_args_extra,
                log_samples=log_samples,
                device=device,
                tasks_dir=tasks_dir,
            )
            if dry_run:
                comandos.append({"corte": corte, "accion": "ejecutar", "comando": cmd})
                continue

            salida_res.mkdir(parents=True, exist_ok=True)
            tmp_corte = Path(tempfile.mkdtemp(dir=salida_res, prefix=f".tmp_{corte}_"))
            cmd_tmp = construir_comando(
                ruta_modelo,
                tmp_corte,
                batch_size=batch_size,
                model_args_extra=model_args_extra,
                log_samples=log_samples,
                device=device,
                tasks_dir=tasks_dir,
            )
            try:
                proc = runner(cmd_tmp, cwd=ROOT, check=False)
                if getattr(proc, "returncode", 1) != 0:
                    raise RuntimeError(
                        f"lm_eval falló en {corte} con código {getattr(proc, 'returncode', 1)}."
                    )
                tras_eval = leer_resultado_corte(
                    tmp_corte,
                    frozen,
                    ruta_modelo_esperada=ruta_modelo,
                    meta_esperada=meta_esperada,
                    exigir_muestras=log_samples,
                )
                if tras_eval is None:
                    raise ValueError(f"{corte}: lm_eval terminó sin crear results_*.json en {tmp_corte}.")
                if not resumenes_invalidados:
                    _invalidar_resumenes(salida_res)
                    resumenes_invalidados = True
                _reemplazar_directorio_seguro(tmp_corte, dir_corte, salida_res)
                if meta_esperada is not None:
                    _escribir_atomico(ruta_meta, json.dumps(meta_esperada, indent=2, ensure_ascii=False) + "\n")
            except Exception:
                if tmp_corte.exists():
                    shutil.rmtree(tmp_corte, ignore_errors=True)
                raise

            tras_swap = leer_resultado_corte(
                dir_corte,
                frozen,
                ruta_modelo_esperada=ruta_modelo,
                meta_esperada=meta_esperada,
                ruta_meta=ruta_meta,
                exigir_muestras=log_samples,
            )
            assert tras_swap is not None
            ruta_json, bpb = tras_swap
            reutilizado = False

        ponderado = calcular_ponderado(bpb)
        try:
            rel_json = str(ruta_json.relative_to(salida_res))
        except ValueError:
            rel_json = str(ruta_json)

        fila: dict[str, Any] = {
            "corte": corte,
            "es": str(bpb["es"]),
            "ca": str(bpb["ca"]),
            "gl": str(bpb["gl"]),
            "eu": str(bpb["eu"]),
            "ponderado": str(ponderado),
            "reutilizado": reutilizado,
            "resultado_json": rel_json,
        }
        if corte in tokens_por_corte:
            fila["tokens"] = tokens_por_corte[corte]
        filas.append(fila)

    if dry_run:
        return {
            "dry_run": True,
            "examen_version": frozen["version"],
            "salida": str(salida_res),
            "acciones": comandos,
            "avisos": avisos,
        }

    tabla_md = formatear_tabla(filas)
    resumen_salida: dict[str, Any] = {
        "examen_version": frozen["version"],
        "pesos": dict(PESOS),
        "completo": tuple(cortes) == CORTES,
        "cortes": filas,
        "final": next((f for f in filas if f["corte"] == "ck_100"), None),
        "metadatos_run": meta_run,
        "avisos": avisos,
    }
    _escribir_atomico(salida_res / "evolucion_bpb.json", json.dumps(resumen_salida, indent=2, ensure_ascii=False) + "\n")
    _escribir_atomico(salida_res / "tabla_bpb.md", tabla_md)
    resumen_salida["tabla_md"] = tabla_md
    return resumen_salida


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("run", type=Path, help="carpeta del entrenamiento con ck_010 .. ck_100")
    ap.add_argument(
        "--salida",
        type=Path,
        help="carpeta de salida de evaluaciones (por defecto <run>/eval_bpb)",
    )
    ap.add_argument(
        "--cortes",
        nargs="+",
        choices=CORTES,
        help="subconjunto de checkpoints a evaluar (por defecto los cinco)",
    )
    ap.add_argument("--batch-size", default="auto", help="valor de --batch_size para lm_eval (por defecto: auto)")
    ap.add_argument(
        "--model-args-extra",
        help="pares clave=valor permitidos para --model_args (p. ej. dtype=bfloat16,trust_remote_code=True)",
    )
    ap.add_argument("--device", help="valor opcional de --device para lm_eval (p. ej. cuda:0)")
    ap.add_argument(
        "--log-samples",
        action="store_true",
        help="activa --log_samples en lm_eval y verifica los 4 JSONL de muestras por corte",
    )
    ap.add_argument("--forzar", action="store_true", help="re-evalúa en carpeta temporal y sustituye si valida")
    ap.add_argument("--dry-run", action="store_true", help="muestra los comandos sin ejecutar lm_eval")
    ap.add_argument(
        "--solo-resumen",
        action="store_true",
        help="valida resultados ya existentes en --salida y regenera evolucion_bpb.json y tabla_bpb.md",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    salida = args.salida or (args.run / "eval_bpb")
    try:
        cortes = normalizar_cortes(args.cortes)
        resultado = evaluar_ejecucion(
            args.run,
            salida,
            cortes=cortes,
            batch_size=args.batch_size,
            model_args_extra=args.model_args_extra,
            log_samples=args.log_samples,
            device=args.device,
            forzar=args.forzar,
            dry_run=args.dry_run,
            solo_resumen=args.solo_resumen,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Error: {exc}")

    if resultado.get("dry_run"):
        for item in resultado["acciones"]:
            if item["accion"] == "reutilizar":
                print(f"[{item['corte']}] reutilizar: {item['resultado_json']}")
            else:
                print(f"[{item['corte']}] {shlex.join(item['comando'])}")
    else:
        print(resultado["tabla_md"], end="")
        print(f"\nGuardado en {salida / 'evolucion_bpb.json'} y {salida / 'tabla_bpb.md'}")

    for aviso in resultado.get("avisos", []):
        print(f"AVISO: {aviso}", file=sys.stderr)


if __name__ == "__main__":
    main()
