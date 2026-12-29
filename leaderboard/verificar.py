#!/usr/bin/env python3
"""Vuelve a evaluar los pesos publicados de un envío y compara con las cifras declaradas.

  python leaderboard/verificar.py leaderboard/envios/SEMANA/NOMBRE            # checkpoint final
  python leaderboard/verificar.py leaderboard/envios/SEMANA/NOMBRE --todos    # los cinco

Descarga configuración y pesos en safetensors, y sustituye el tokenizador por el oficial.

Si el modelo trae código propio no lo ejecuta. Léelo en la revisión declarada y, si te parece
seguro, repite con --codigo-revisado. Ese código se ejecuta en tu máquina sin aislamiento.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from comun import CORTES, PESOS, RAIZ, comprobar, leer, puntuar

PROYECTO = RAIZ.parent
TOKENIZADOR = PROYECTO / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
TOLERANCIA = 0.001  # BPB por lengua; cubre las diferencias entre GPUs y tamaños de lote


def preparar_modelo(carpeta, codigo_revisado=False):
    """Pone el tokenizador oficial. Devuelve True si el modelo necesita ejecutar su código."""
    if not (carpeta / "config.json").exists() or not list(carpeta.glob("*.safetensors")):
        raise ValueError(f"{carpeta.name}: faltan config.json o los pesos en safetensors")
    auto_map = leer(carpeta / "config.json").get("auto_map")
    if auto_map and not codigo_revisado:
        raise ValueError(f"{carpeta.name}: el modelo trae código propio. Léelo y repite con --codigo-revisado")
    if auto_map and "--" in json.dumps(auto_map):
        raise ValueError(f"{carpeta.name}: el código apunta a otro repositorio, que no tiene revisión fijada")
    shutil.copyfile(TOKENIZADOR, carpeta / "tokenizer.json")
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<bos>", "eos_token": "<eos>",
              "clean_up_tokenization_spaces": False}
    (carpeta / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return bool(auto_map)


def diferencias(declarado, medido, tolerancia=TOLERANCIA):
    return [f"{l}: declarado {declarado[l]:.4f} y medido {medido[l]:.4f}"
            for l in PESOS if abs(declarado[l] - medido[l]) > tolerancia]


def contar_parametros(carpeta):
    from safetensors import safe_open

    total = 0
    for fichero in carpeta.glob("*.safetensors"):
        with safe_open(fichero, framework="pt") as f:
            for nombre in f.keys():
                forma = f.get_slice(nombre).get_shape()
                n = 1
                for d in forma:
                    n *= d
                total += n
    return total


def evaluar(modelo, salida, con_codigo=False, lote="auto"):
    argumentos = f"pretrained={modelo},prefix_token_id=1" + (",trust_remote_code=True" if con_codigo else "")
    subprocess.run([sys.executable, "-X", "utf8", "-m", "lm_eval", "--model", "hf", "--model_args", argumentos,
                    "--tasks", "spanislm_bpb_heldout",
                    "--include_path", str(PROYECTO / "evals" / "bpb_heldout" / "tasks"),
                    "--batch_size", lote, "--output_path", str(salida)], check=True, cwd=PROYECTO)
    hallados = list(salida.rglob("results_*.json"))
    if len(hallados) != 1:
        raise ValueError("lm-eval no ha dejado un único resultado")
    return puntuar(leer(hallados[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("envio", type=Path)
    ap.add_argument("--todos", action="store_true", help="verifica los cinco checkpoints")
    ap.add_argument("--codigo-revisado", action="store_true", help="he leído el código del modelo y acepto ejecutarlo")
    ap.add_argument("--lote", default="auto", help="batch_size de lm-eval, bájalo si falta memoria")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    carpeta = args.envio.resolve()
    fallos = []
    try:
        envio = comprobar(carpeta)
        cortes = CORTES if args.todos else CORTES[-1:]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            snapshot_download(envio["pesos"]["repo"], revision=envio["pesos"]["revision"], local_dir=tmp / "pesos",
                              allow_patterns=[f"{c}/{p}" for c in cortes for p in
                                              ("config.json", "*.safetensors*") + (("*.py",) if args.codigo_revisado else ())])
            for corte in cortes:
                modelo = tmp / "pesos" / corte
                con_codigo = preparar_modelo(modelo, args.codigo_revisado)
                medido = evaluar(modelo, tmp / "eval" / corte, con_codigo, args.lote)
                declarado = puntuar(leer(carpeta / "bpb" / f"{corte}.json"))
                fallos += [f"{corte} {d}" for d in diferencias(declarado, medido)]
            parametros = contar_parametros(tmp / "pesos" / cortes[-1])
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"No se pudo verificar. {error}")

    declarados = envio["parametros"]["totales"]
    print(f"Parámetros en los pesos: {parametros}. Declarados: {declarados}.")
    if abs(parametros - declarados) > 0.001 * declarados:
        print("AVISO: los parámetros no coinciden. Revisa el envío.")
    if fallos:
        sys.exit("Las puntuaciones NO coinciden.\n" + "\n".join(fallos))
    print(f"Las puntuaciones coinciden ({', '.join(cortes)}).")


if __name__ == "__main__":
    main()
