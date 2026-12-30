"""Compara la tasa del router y la pérdida de entrenamiento en el registro por paso.

Lee el `log.jsonl` que escribe `train.py`, con una línea por paso y los campos `step`, `nll` y `rate`.
`rate` es la fracción de scores por encima del umbral, que sigue a la mediana de los scores. No es la
compresión aplicada: `boundaries()` conserva siempre 10 de cada 20 posiciones.

    python hnet/registro.py resultados/hnet/mini-s101/log.jsonl [--json salida.json] [--grafica salida.png]

Solo usa la biblioteca estándar. La gráfica necesita matplotlib.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

from budget import CUTS

VENTANA, Z = 50, 6.0


def leer(ruta):
    filas = [json.loads(linea) for linea in Path(ruta).read_text().splitlines() if linea.strip()]
    pasos = [f["step"] for f in filas]
    if pasos != list(range(1, len(pasos)+1)):
        raise ValueError("El registro debe tener pasos consecutivos desde 1")
    return filas


def correlacion(a, b):
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    num = sum((x-ma)*(y-mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
    return num/den if den else float("nan")


def sin_tendencia(a, w=VENTANA):
    m = w//2
    return [a[i]-sum(a[i-m:i+m+1])/(2*m+1) for i in range(m, len(a)-m)]


def z_robusto(valor, vecinos):
    mediana = statistics.median(vecinos)
    mad = statistics.median(abs(x-mediana) for x in vecinos)
    if mad:
        return (valor-mediana)/(1.4826*mad), mediana
    # Vecinos idénticos: cualquier diferencia es un pico.
    return math.copysign(math.inf, valor-mediana) if valor != mediana else 0.0, mediana


def picos(serie, previa=False, w=VENTANA, z=Z):
    """Pasos que se separan más de z desviaciones robustas de la mediana de sus vecinos.

    Con previa=True solo se miran los w pasos anteriores, como haría un aviso durante el entrenamiento.
    """
    salida = []
    fin = len(serie) if previa else len(serie)-w
    for i in range(w, fin):
        vecinos = serie[i-w:i] if previa else serie[i-w:i+w+1]
        valor, mediana = z_robusto(serie[i], vecinos)
        if abs(valor) > z and (valor > 0 or not previa):
            salida.append({"paso": i+1, "valor": serie[i], "mediana": mediana, "z": valor})
    return salida


def analizar(filas):
    rate, nll = [f["rate"] for f in filas], [f["nll"] for f in filas]
    dr = [rate[i]-rate[i-1] for i in range(1, len(rate))]
    dn = [nll[i]-nll[i-1] for i in range(1, len(nll))]
    cortes = {}
    for paso, pct in CUTS.items():
        if paso <= len(filas):
            tramo = slice(max(0, paso-VENTANA), paso)
            cortes[f"{pct:03d}"] = {"paso": paso, "rate_media": statistics.fmean(rate[tramo]),
                                     "nll_media": statistics.fmean(nll[tramo])}
    saltos = picos(nll, previa=True)
    for s in saltos:
        i = s["paso"]-1
        s["delta_rate"] = rate[i]-statistics.median(rate[i-VENTANA:i])
    return {
        "pasos": len(filas),
        "rate": {"min": min(rate), "max": max(rate), "final": rate[-1]},
        "cortes": cortes,
        "picos_rate": picos(rate),
        "saltos_nll": saltos,
        "correlacion_cambios": correlacion(dr, dn),
        "correlacion_sin_tendencia": correlacion(sin_tendencia(rate), sin_tendencia(nll)),
    }


def grafica(filas, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paso = [f["step"] for f in filas]
    rate, nll = [f["rate"] for f in filas], [f["nll"] for f in filas]

    def media(a, w=25):
        return [statistics.fmean(a[max(0, i-w+1):i+1]) for i in range(len(a))]

    fig, (arriba, abajo) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [2, 1]})
    arriba.plot(paso, nll, color="#bbbbbb", lw=.5)
    arriba.plot(paso, media(nll), color="#1f4e79", lw=1.2, label="nll de entrenamiento (media de 25)")
    arriba.set_xlabel("paso")
    arriba.set_ylabel("nll")
    derecha = arriba.twinx()
    derecha.plot(paso, rate, color="#e8a87c", lw=.5, alpha=.6)
    derecha.plot(paso, media(rate), color="#c0392b", lw=1.2, label="rate del router (media de 25)")
    derecha.set_ylabel("rate")
    for c in CUTS:
        arriba.axvline(c, color="#888888", ls=":", lw=.8)
    a, b = arriba.get_legend_handles_labels()
    c, d = derecha.get_legend_handles_labels()
    arriba.legend(a+c, b+d, loc="upper right")
    abajo.scatter([rate[i]-rate[i-1] for i in range(1, len(rate))],
                  [nll[i]-nll[i-1] for i in range(1, len(nll))], s=2, alpha=.3, color="#1f4e79")
    abajo.set_xlabel("cambio de rate entre pasos")
    abajo.set_ylabel("cambio de nll")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("registro", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--grafica", type=Path)
    args = p.parse_args()
    filas = leer(args.registro)
    r = analizar(filas)
    print(f"{r['pasos']} pasos · rate entre {r['rate']['min']:.3f} y {r['rate']['max']:.3f}, final {r['rate']['final']:.3f}")
    for pct, c in r["cortes"].items():
        print(f"  {pct} % (paso {c['paso']}): rate {c['rate_media']:.4f} · nll {c['nll_media']:.4f} (media de {VENTANA})")
    print(f"Picos de rate (|z| > {Z}): {len(r['picos_rate'])}")
    for s in r["picos_rate"]:
        print(f"  paso {s['paso']}: {s['valor']:.4f} frente a {s['mediana']:.4f} (z {s['z']:+.1f})")
    print(f"Saltos de nll (z > {Z} sobre los {VENTANA} pasos previos): {len(r['saltos_nll'])}")
    for s in r["saltos_nll"]:
        print(f"  paso {s['paso']}: {s['valor']:.4f} frente a {s['mediana']:.4f} (z {s['z']:+.1f}), rate {s['delta_rate']:+.4f}")
    print(f"Correlación entre cambios de rate y nll: {r['correlacion_cambios']:+.3f}")
    print(f"Correlación sin tendencia ({VENTANA+1} pasos): {r['correlacion_sin_tendencia']:+.3f}")
    if args.json:
        args.json.write_text(json.dumps(r, indent=2, ensure_ascii=False)+"\n")
    if args.grafica:
        grafica(filas, args.grafica)


if __name__ == "__main__":
    main()
