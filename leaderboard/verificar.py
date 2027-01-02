#!/usr/bin/env python3
"""Vuelve a evaluar los pesos publicados de un envío y compara con las cifras declaradas.

  python leaderboard/verificar.py leaderboard/envios/SEMANA/NOMBRE            # checkpoint final
  python leaderboard/verificar.py leaderboard/envios/SEMANA/NOMBRE --todos    # los cinco

Descarga configuración y pesos en safetensors, y sustituye el tokenizador por el oficial.
Además comprueba la ventana que usará lm-eval y que las predicciones no cambien al cambiar
tokens posteriores ni otro documento del mismo lote, porque esas fugas se repiten al reevaluar.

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
VENTANA = 1000
TOLERANCIA_LOGITS = 1e-4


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


def revisar_modelo(carpeta, con_codigo=False):
    """Fallos de ventana y de fugas, con el modelo cargado como lo carga lm-eval."""
    import torch
    from lm_eval.models.utils import resolve_max_length
    from transformers import AutoModelForCausalLM, AutoTokenizer

    modelo = AutoModelForCausalLM.from_pretrained(carpeta, trust_remote_code=con_codigo, dtype=torch.float32)
    ventana = resolve_max_length(modelo.config, AutoTokenizer.from_pretrained(carpeta))
    fallos = [] if ventana == VENTANA else [f"lm-eval evaluaría con una ventana de {ventana} tokens y no de {VENTANA}"]
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    return fallos + fugas(modelo.to(dispositivo).eval(), modelo.config.vocab_size)


def fugas(modelo, vocab, largo=VENTANA):
    """Cambia tokens que el modelo no debería ver y mira si cambian las predicciones anteriores."""
    import torch

    g = torch.Generator().manual_seed(0)
    corte = largo // 2
    base = torch.randint(2, vocab, (2, largo), generator=g)
    base[:, 0] = 1
    futuro = base.clone()
    futuro[0, corte:] = torch.randint(2, vocab, (largo - corte,), generator=g)
    vecino = base.clone()
    vecino[1, 1:] = torch.randint(2, vocab, (largo - 1,), generator=g)
    dispositivo = next(modelo.parameters()).device
    with torch.no_grad():  # sin attention_mask, como llama lm-eval al calcular el BPB
        a, b, c = (modelo(x.to(dispositivo)).logits[0].float() for x in (base, futuro, vecino))
    fallos = []
    if not torch.allclose(a[:corte], b[:corte], atol=TOLERANCIA_LOGITS):
        fallos.append("las predicciones cambian al cambiar tokens posteriores")
    if not torch.allclose(a, c, atol=TOLERANCIA_LOGITS):
        fallos.append("las predicciones de un documento cambian al cambiar otro del mismo lote")
    return fallos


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
    subprocess.run([sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", argumentos,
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
                fallos += [f"{corte} {f}" for f in revisar_modelo(modelo, con_codigo)]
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
        sys.exit("El envío NO pasa la verificación.\n" + "\n".join(fallos))
    print(f"Las puntuaciones coinciden, la ventana es de {VENTANA} y no hay fugas ({', '.join(cortes)}).")


if __name__ == "__main__":
    main()
