#!/usr/bin/env python3
"""Orquestador del panel de transferencia, repetición, FLORES y GGUF.

Descarga los 11 checkpoints públicos fijados a sus revisiones exactas de Hugging Face
(verificadas contra leaderboard/LEADERBOARD.md y los PR abiertos), ejecuta
diagnostico_transferencia.py sobre cada modelo, calcula comparaciones bootstrap
pareadas frente a `baseline` y `glm4-moe-32e` (#97), y genera un resumen en JSON y Markdown.

Por defecto solo procesa los modelos nativos de Hugging Face. Para incluir modelos
con código propio (`auto_map` / `trust_remote_code`) hay que pasar --include-custom y,
para evaluarlos, --codigo-revisado tras leer su código. Con --docker-image se aíslan
con --network=none; sin ella, su código se ejecuta en el host.

Uso:
  python scripts/panel_transferencia.py --repo RUTA_PARAMETRO_GOLFO --download-only
  python scripts/panel_transferencia.py --repo RUTA_PARAMETRO_GOLFO --native-only --dtype fp32
  python scripts/panel_transferencia.py --repo RUTA_PARAMETRO_GOLFO --include-custom \
      --codigo-revisado --docker-image mi-imagen-eval:latest --flores-dir RUTA_FLORES
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

RAIZ_SCRIPT = Path(__file__).resolve().parents[1]
HERRAMIENTA = RAIZ_SCRIPT / "evals" / "bpb_heldout" / "tools" / "diagnostico_transferencia.py"
if str(HERRAMIENTA.parent) not in sys.path:
    sys.path.insert(0, str(HERRAMIENTA.parent))

from diagnostico_transferencia import comparar_jsons  # noqa: E402

PANEL = [
    {
        "nombre": "baseline",
        "repo": "rubenfb23/parametro-golfo-baseline",
        "revision": "c189f59ea71dba6ea6024bca417bad80d575182a",
        "tipo": "native",
        "bpb_declarado": 1.1688,
        "nota": "Referencia GPTNeoX 12L denso",
    },
    {
        "nombre": "normuon-v4",
        "repo": "maarcoscuesta18/parametro-golfo-minigolfo-normuon-v4-s101",
        "revision": "f6f76cd6291359617608c47a96b6bdf4346abde3",
        "tipo": "native",
        "bpb_declarado": 1.0830,
        "nota": "GPT denso con NorMuon V4 (PR #67)",
    },
    {
        "nombre": "qwen3-muon-5080",
        "repo": "Javixy/parametro-golfo-minigolfo-qwen3-muon-5080",
        "revision": "b63c3d19264c9b5647381d239cec4339f7421b6a",
        "tipo": "native",
        "bpb_declarado": 1.0955,
        "nota": "Qwen3 nativo d=640 (fallback Q4_0 en ne[0]%256!=0, PR #69)",
    },
    {
        "nombre": "glm4-moe-32e",
        "repo": "Champikch/minigolfo-glm4-moe-32e-normuon",
        "revision": "b3d49c96854177a391c4fb1b8d3054dd33753924",
        "tipo": "native",
        "bpb_declarado": 1.0238,
        "nota": "Glm4Moe nativo d=512, 32 expertos (PR #97)",
    },
    {
        "nombre": "loop-70m-pure",
        "repo": "AlexDopico/minigolfo-loop-70m-k2-rotate-pure",
        "revision": "4c29fae862fa36e6ebca5df6810e75813df9b7a3",
        "tipo": "custom",
        "bpb_declarado": 1.0834,
        "nota": "Looped Transformer puro 70M (PR #86)",
    },
    {
        "nombre": "loop-74m-copy",
        "repo": "AlexDopico/minigolfo-loop-74m-k2-rotate-copy",
        "revision": "e1fd00b0ca241e2b7cf7c697871edac422a21c98",
        "tipo": "custom",
        "bpb_declarado": 1.0584,
        "nota": "Looped Transformer con copia 74M (PR #87)",
    },
    {
        "nombre": "lorca",
        "repo": "f1rediablo/minigolfo-lorca-s101",
        "revision": "4558b0e4ecbcb2c03df3389a8d8dd1c1c23a13a0",
        "tipo": "custom",
        "bpb_declarado": 1.0235,
        "nota": "Spline-KAN + salida adaptativa 6 ramas (PR #104)",
    },
    {
        "nombre": "lorca-suave",
        "repo": "f1rediablo/minigolfo-lorca-suave-s101",
        "revision": "12c184b6c28b09d9b69a67b33180cdd2fb15d03a",
        "tipo": "custom",
        "bpb_declarado": 1.0203,
        "nota": "Lorca con reponderado suave (PR #105)",
    },
    {
        "nombre": "cauce-moe16",
        "repo": "maarcoscuesta18/parametro-golfo-minigolfo-cauce-moe16-v5-bal-s101",
        "revision": "c8cd5c9f356746531d0bea442f693860796aef40",
        "tipo": "custom",
        "bpb_declarado": 1.0130,
        "nota": "Cauce MoE-16 + copia causal (PR #108)",
    },
    {
        "nombre": "engram-moe-20m",
        "repo": "hsilvosa/minigolfo-engram-moe-20m",
        "revision": "5d55e9347a5ce6f0763124eed526e7d0fab59447",
        "tipo": "custom",
        "bpb_declarado": 0.9430,
        "nota": "MoE-48 top-2 + Engram + lex_v3 + 9 ramas (PR #124)",
    },
    {
        "nombre": "machado",
        "repo": "f1rediablo/minigolfo-machado-s101",
        "revision": "d60b68a2fd773a25d793896fd85e1fb68b2f9863",
        "tipo": "custom",
        "bpb_declarado": 0.9393,
        "nota": "MoE-48 top-3 + lex_v5 + 2-depth ROSA + 10 ramas (PR #131)",
    },
]

REFERENCIAS_BOOTSTRAP = ("baseline", "glm4-moe-32e")


def seleccionar_modelos(include_custom=False, filtro=None):
    """Filtra el manifiesto del panel según tipo (native/custom) y nombres pedidos."""
    modelos = list(PANEL)
    if not include_custom:
        modelos = [m for m in modelos if m["tipo"] == "native"]
    if filtro:
        pedidos = {x.strip() for x in filtro.split(",") if x.strip()}
        desconocidos = pedidos - {m["nombre"] for m in PANEL}
        if desconocidos:
            raise ValueError(f"modelos desconocidos en --models: {sorted(desconocidos)}")
        modelos = [m for m in modelos if m["nombre"] in pedidos]
    return modelos


def resolver_dir_checkpoint(snapshot_dir):
    """Localiza la carpeta con config.json y *.safetensors (raíz o ck_100/)."""
    base = Path(snapshot_dir)
    if (base / "config.json").is_file() and list(base.glob("*.safetensors")):
        return base
    for sub in ("ck_100", "final", "checkpoint"):
        cand = base / sub
        if (cand / "config.json").is_file() and list(cand.glob("*.safetensors")):
            return cand
    # Último recurso: primer subdirectorio con config.json y safetensors
    for cfg in sorted(base.rglob("config.json")):
        if list(cfg.parent.glob("*.safetensors")):
            return cfg.parent
    raise FileNotFoundError(f"no se encontró config.json + *.safetensors dentro de {snapshot_dir}")


def descargar_modelo(entry, cache_dir, incluir_py=False):
    """Descarga un checkpoint fijado por revisión exacta usando huggingface_hub."""
    from huggingface_hub import snapshot_download

    destino = Path(cache_dir) / entry["nombre"] / entry["revision"]
    patrones = [
        "config.json",
        "*.safetensors",
        "*.safetensors.index.json",
        "ck_100/config.json",
        "ck_100/*.safetensors",
        "ck_100/*.safetensors.index.json",
    ]
    if incluir_py:
        patrones.extend(["*.py", "ck_100/*.py"])
    print(f"descargando {entry['nombre']} ({entry['repo']} @ {entry['revision'][:10]}) ...", flush=True)
    snapshot_download(
        repo_id=entry["repo"],
        revision=entry["revision"],
        local_dir=str(destino),
        allow_patterns=patrones,
    )
    return resolver_dir_checkpoint(destino)


def construir_comando_eval(entry, modelo_dir, out_json, args):
    """Construye la línea de comandos (directa o en Docker --network=none para custom)."""
    es_custom = entry["tipo"] == "custom"
    if es_custom and args.docker_image:
        repo_abs = str(Path(args.repo).resolve())
        modelo_abs = str(Path(modelo_dir).resolve())
        out_abs = str(Path(out_json).resolve())
        out_dir_abs = str(Path(out_json).resolve().parent)
        tool_abs = str(HERRAMIENTA.resolve())
        cmd = [
            "docker", "run", "--rm", "--network=none", "--gpus", "all",
            "-v", f"{repo_abs}:/repo:ro",
            "-v", f"{modelo_abs}:/modelo:ro",
            "-v", f"{tool_abs}:/tool/diagnostico_transferencia.py:ro",
            "-v", f"{out_dir_abs}:/out:rw",
        ]
        flores_args = []
        if args.flores_dir:
            flores_abs = str(Path(args.flores_dir).resolve())
            cmd.extend(["-v", f"{flores_abs}:/flores:ro"])
            flores_args = ["--flores-dir", "/flores"]
        cmd.extend([
            args.docker_image,
            "python3", "/tool/diagnostico_transferencia.py",
            "--modelo", "/modelo",
            "--repo", "/repo",
            "--dtype", args.dtype,
            "--batch-size", str(args.batch_size),
            "--etiqueta", f"{entry['repo']}@{entry['revision']}",
            "--salida", f"/out/{Path(out_abs).name}",
            *flores_args,
        ])
        if args.codigo_revisado:
            cmd.append("--codigo-revisado")
        if args.device:
            cmd.extend(["--device", args.device])
        if args.limite_docs:
            cmd.extend(["--limite-docs", str(args.limite_docs)])
        return cmd

    cmd = [
        sys.executable, str(HERRAMIENTA),
        "--modelo", str(modelo_dir),
        "--repo", str(args.repo),
        "--dtype", args.dtype,
        "--batch-size", str(args.batch_size),
        "--etiqueta", f"{entry['repo']}@{entry['revision']}",
        "--salida", str(out_json),
    ]
    if args.device:
        cmd.extend(["--device", args.device])
    if args.limite_docs:
        cmd.extend(["--limite-docs", str(args.limite_docs)])
    if args.flores_dir:
        cmd.extend(["--flores-dir", str(args.flores_dir)])
    elif args.eval_flores:
        cmd.append("--eval-flores")
    if es_custom and args.codigo_revisado:
        cmd.append("--codigo-revisado")
    return cmd


def _fmt(val, prec=4):
    if val is None:
        return "n/d"
    return f"{val:.{prec}f}"


def _fmt_delta(inf):
    if not inf or inf.get("punto") is None or inf.get("ic95", [None])[0] is None:
        return "n/d"
    lo, hi = inf["ic95"]
    return f"{inf['punto']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def generar_resumen_markdown(resultados, bootstraps):
    """Genera un informe Markdown completo del panel de transferencia."""
    meta_por_nombre = {m["nombre"]: m for m in PANEL}
    lineas = [
        "# Resumen del panel de transferencia (parametro-golfo)",
        "",
        "Evaluación unificada con ventana estricta `max_seq_len=1000`, `prefix_token_id=1`, "
        "descomposición 2×2 por repetición de 3-gramas y auditoría GGUF/`llama.cpp`.",
        "",
        "## 1. BPB global, por lengua, por fuente y FLORES",
        "",
        "| Modelo | Tipo | Decl. | Medido | ES | CA | GL | EU | Boletines | Wiki | FLORES |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for nombre, data in resultados.items():
        meta = meta_por_nombre.get(nombre, {})
        ex = data.get("examen", {})
        pl = ex.get("por_lengua", {})
        ps = ex.get("por_source", {})
        fl = data.get("flores", {})
        lineas.append(
            f"| `{nombre}` | {meta.get('tipo', 'n/d')} | {_fmt(meta.get('bpb_declarado'))} | "
            f"{_fmt(ex.get('bpb_ponderado'))} | "
            f"{_fmt(pl.get('es', {}).get('bpb'))} | {_fmt(pl.get('ca', {}).get('bpb'))} | "
            f"{_fmt(pl.get('gl', {}).get('bpb'))} | {_fmt(pl.get('eu', {}).get('bpb'))} | "
            f"{_fmt(ps.get('boletines_v0', {}).get('bpb_ponderado'))} | "
            f"{_fmt(ps.get('persus_v1', {}).get('bpb_ponderado'))} | "
            f"{_fmt(fl.get('bpb_ponderado'))} |"
        )

    versiones = sorted({
        d["flores"]["fuente"].get("version", "no declarada")
        for d in resultados.values()
        if d.get("flores", {}).get("fuente")
    })
    if versiones:
        lineas.extend(["", f"Versión de FLORES: {', '.join(versiones)}."])

    lineas.extend([
        "",
        "## 2. Descomposición 2×2 (fuente × repetición 3-grama, BPB ponderado)",
        "",
        "| Modelo | % bytes rep3 | rep3 global | nov3 global | bol/rep3 | bol/nov3 | wiki/rep3 | wiki/nov3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for nombre, data in resultados.items():
        m3 = data.get("examen", {}).get("matriz_2x2", {})
        c2 = m3.get("celdas_2x2", {})
        frac = m3.get("repeat_frac_bytes")
        frac_str = f"{100 * frac:.2f}%" if frac is not None else "n/d"
        lineas.append(
            f"| `{nombre}` | {frac_str} | "
            f"{_fmt(m3.get('repeat_3gram', {}).get('bpb_ponderado'))} | "
            f"{_fmt(m3.get('novel_3gram', {}).get('bpb_ponderado'))} | "
            f"{_fmt(c2.get('boletines_v0/repeat_3gram', {}).get('bpb_ponderado'))} | "
            f"{_fmt(c2.get('boletines_v0/novel_3gram', {}).get('bpb_ponderado'))} | "
            f"{_fmt(c2.get('persus_v1/repeat_3gram', {}).get('bpb_ponderado'))} | "
            f"{_fmt(c2.get('persus_v1/novel_3gram', {}).get('bpb_ponderado'))} |"
        )

    lineas.extend([
        "",
        "## 3. Auditoría GGUF / `llama.cpp`",
        "",
        "| Modelo | Arquitectura | Nativo HF | Arquitectura en `llama.cpp` | Params | Fallback Q4_0 | BF16 (MiB) | GGUF est. (MiB) | bpw est. |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for nombre, data in resultados.items():
        ga = data.get("gguf_audit", {})
        arq = ",".join(ga.get("architectures") or []) or "n/d"
        nativo = "sí" if ga.get("native_hf") else "no"
        reg = "sí" if ga.get("llama_cpp_registered") else "no"
        par = f"{ga.get('total_params', 0):,}" if ga.get("total_params") else "n/d"
        if ga.get("llama_cpp_registered"):
            fb = ga.get("tq2_0_fallback_pct")
            fb_str = f"{fb:.2f}%" if fb is not None else "n/d"
            gguf_mb = _fmt(ga.get("gguf_est_mb"), 2)
            gguf_bpw = _fmt(ga.get("gguf_est_bpw"), 3)
        else:
            fb_str = gguf_mb = gguf_bpw = "n/a (sin conversor GGUF)"
        lineas.append(
            f"| `{nombre}` | `{arq}` | {nativo} | {reg} | {par} | {fb_str} | "
            f"{_fmt(ga.get('bf16_mb'), 2)} | {gguf_mb} | {gguf_bpw} |"
        )

    lineas.extend([
        "",
        "La columna Arquitectura en `llama.cpp` sale según una lista fija de arquitecturas con "
        "conversor; no se ha convertido ni cuantizado ningún modelo.",
    ])

    num = 4
    for ref_nombre, comps in bootstraps.items():
        if not comps:
            continue
        lineas.extend([
            "",
            f"## {num}. Bootstrap pareado frente a `{ref_nombre}` (Δ = ref − modelo; positivo = modelo mejor)",
            "",
            "| Modelo | Δ ponderado [IC95] | Δ boletines | Δ wiki | Δ rep3 | Δ nov3 | Δ FLORES |",
            "|---|---|---|---|---|---|---|",
        ])
        for mod_nombre, comp in comps.items():
            m = comp.get("metricas", {})
            lineas.append(
                f"| `{mod_nombre}` | {_fmt_delta(m.get('ponderado'))} | "
                f"{_fmt_delta(m.get('boletines_v0'))} | "
                f"{_fmt_delta(m.get('persus_v1'))} | "
                f"{_fmt_delta(m.get('repeat_3gram'))} | "
                f"{_fmt_delta(m.get('novel_3gram'))} | "
                f"{_fmt_delta(m.get('flores_ponderado'))} |"
            )
        num += 1

    return "\n".join(lineas) + "\n"


def construir_resumen_y_bootstraps(resultados, out_dir, replicates=5000, seed=20261228):
    """Calcula bootstrap pareado contra baseline y glm4-moe-32e y escribe JSON + Markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bootstraps = {}

    for ref in REFERENCIAS_BOOTSTRAP:
        if ref not in resultados:
            continue
        comps = {}
        for nombre, data in resultados.items():
            if nombre == ref:
                continue
            comp = comparar_jsons(resultados[ref], data, replicates=replicates, seed=seed)
            comps[nombre] = comp
        if comps:
            bootstraps[ref] = comps
            (out_dir / f"bootstrap_vs_{ref}.json").write_text(
                json.dumps(comps, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
            )

    resumen_md = generar_resumen_markdown(resultados, bootstraps)
    (out_dir / "resumen_panel.md").write_text(resumen_md, encoding="utf-8")

    resumen_json = {
        "modelos_evaluados": list(resultados.keys()),
        "replicates": replicates,
        "seed": seed,
        "panel": [m for m in PANEL if m["nombre"] in resultados],
        "bootstraps_refs": list(bootstraps.keys()),
    }
    (out_dir / "resumen_panel.json").write_text(
        json.dumps(resumen_json, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return resumen_md, bootstraps


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--repo", required=True, help="raíz del repo parametro-golfo")
    ap.add_argument("--cache-dir", default="resultados/cache_panel", help="carpeta de caché de snapshots HF")
    ap.add_argument("--out-dir", default="resultados/panel", help="carpeta de salida JSON/Markdown")
    ap.add_argument("--download-only", action="store_true", help="solo descargar pesos sin evaluar")
    ap.add_argument("--native-only", action="store_true", help="evaluar solo modelos nativos HF (por defecto)")
    ap.add_argument("--include-custom", action="store_true",
                    help="incluir modelos con auto_map/trust_remote_code")
    ap.add_argument("--codigo-revisado", action="store_true",
                    help="confirma que se ha leído el código de los modelos custom; sin --docker-image "
                         "se ejecuta en el host")
    ap.add_argument("--models", default=None, help="subconjunto de nombres separado por comas")
    ap.add_argument("--dtype", choices=["auto", "fp16", "fp32", "bf16"], default="fp32")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None, help="cuda o cpu (default: auto)")
    ap.add_argument("--limite-docs", type=int, default=None, help="limita docs por lengua (pruebas)")
    ap.add_argument("--flores-dir", default=None, help="carpeta local con FLORES devtest")
    ap.add_argument("--eval-flores", action="store_true", help="descargar/evaluar FLORES devtest")
    ap.add_argument("--docker-image", default=None,
                    help="imagen Docker opcional para aislar modelos custom con --network=none")
    ap.add_argument("--replicates", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--skip-existing", action="store_true", help="reutiliza JSON ya generados")
    ap.add_argument("--solo-resumen", action="store_true",
                    help="recalcula bootstraps y resumen Markdown a partir de JSON existentes")
    args = ap.parse_args()

    include_custom = args.include_custom and not args.native_only
    modelos = seleccionar_modelos(include_custom=include_custom, filtro=args.models)

    ejecuta_custom = (not args.download_only and not args.solo_resumen
                      and any(m["tipo"] == "custom" for m in modelos))
    if ejecuta_custom:
        if not args.codigo_revisado:
            ap.error("los modelos custom ejecutan código de terceros: léelo en la revisión fijada "
                     "y repite con --codigo-revisado")
        if not args.docker_image:
            print("AVISO: sin --docker-image el código remoto de los modelos custom se ejecuta "
                  "en el host, con acceso a la red y a tus ficheros.", file=sys.stderr, flush=True)
        elif args.eval_flores and not args.flores_dir:
            ap.error("en Docker (--network=none) FLORES no se puede descargar: pasa --flores-dir")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    if args.download_only:
        for entry in modelos:
            descargar_modelo(entry, cache_dir, incluir_py=(entry["tipo"] == "custom"))
        print(f"descarga completada ({len(modelos)} modelos) en {cache_dir}")
        return

    resultados = {}
    for entry in modelos:
        nombre = entry["nombre"]
        out_json = out_dir / f"{nombre}.json"
        if args.solo_resumen:
            if out_json.is_file():
                resultados[nombre] = json.loads(out_json.read_text(encoding="utf-8"))
            continue
        if args.skip_existing and out_json.is_file():
            print(f"reutilizando {out_json}", flush=True)
            resultados[nombre] = json.loads(out_json.read_text(encoding="utf-8"))
            continue

        modelo_dir = descargar_modelo(entry, cache_dir, incluir_py=(entry["tipo"] == "custom"))
        cmd = construir_comando_eval(entry, modelo_dir, out_json, args)
        print(f"\n== Evaluando {nombre} ==", flush=True)
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        resultados[nombre] = json.loads(out_json.read_text(encoding="utf-8"))

    if not resultados:
        sys.exit("no hay resultados JSON para generar el resumen.")

    resumen_md, _ = construir_resumen_y_bootstraps(
        resultados, out_dir, replicates=args.replicates, seed=args.seed
    )
    print("\n" + resumen_md)
    print(f"Resumen guardado en {out_dir / 'resumen_panel.md'}")


if __name__ == "__main__":
    main()
