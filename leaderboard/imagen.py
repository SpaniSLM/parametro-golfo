"""Tabla adjunta al mensaje fijado de Minigolfo."""
import sys

import piloto
from historico import URL, clasificacion


def dibujar(ruta, referencia, filas, pie, combinada=False):
    from PIL import Image, ImageDraw, ImageFont

    normal, negrita = ("Arial.ttf", "Arial Bold.ttf") if sys.platform == "darwin" else (
        "DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
    titulo = ImageFont.truetype(negrita, 62)
    etiqueta = ImageFont.truetype(normal, 31)
    dato = ImageFont.truetype(normal, 40)
    marca = ImageFont.truetype(negrita, 40)
    blanco, gris, linea = "#f4f4f6", "#aaadb8", "#32343e"
    podio = {1: "#f6ce77", 2: "#c5cfdf", 3: "#dfa17c"}
    alto = 248 + 92 * max(1, len(filas))
    imagen = Image.new("RGB", (1200, alto + (44 if pie else 0)), "#191a20")
    lienzo = ImageDraw.Draw(imagen)

    def texto(x, y, valor, fuente, color=blanco, ancla="lm"):
        lienzo.text((x, y), valor, font=fuente, fill=color, anchor=ancla)

    texto(48, 80, "Minigolfo", titulo)
    destacado = ImageFont.truetype(negrita, 31)
    inicio = 1152 - destacado.getlength(referencia) - 48
    lienzo.rounded_rectangle((inicio, 49, 1152, 117), radius=16, fill="#e1e4ec")
    texto(1128, 83, referencia, destacado, "#191a20", "rm")
    texto(76, 182, "#", etiqueta, gris, "mm")
    texto(150, 182, "Participante", etiqueta, gris)
    columnas = [(745, "Público"), (948, "Privado"), (1152, "Total ↓")] if combinada else [(868, "BPB ↓"), (1152, "Mejora")]
    for x, nombre in columnas:
        texto(x, 182, nombre, etiqueta, gris, "rm")
    if not filas:
        texto(48, 265, "Todavía no hay marcas válidas.", dato, gris)
    for i, (puesto, autor, *datos) in enumerate(filas):
        y = 266 + i * 92
        lienzo.line((48, y - 46, 1152, y - 46), fill=linea, width=2)
        if puesto in podio:
            lienzo.ellipse((45, y - 31, 107, y + 31), fill=podio[puesto])
        texto(76, y, str(puesto), marca, "#191a20" if puesto in podio else gris, "mm")
        ancho = 410 if combinada else 488
        if dato.getlength(autor) > ancho:
            while dato.getlength(autor + "…") > ancho:
                autor = autor[:-1]
            autor += "…"
        texto(150, y, autor, dato)
        if combinada:
            for (x, _), valor in zip(columnas, datos):
                texto(x, y, valor, marca if x == 1152 else dato, blanco if x == 1152 else gris, "rm")
            continue
        bpb, mejora = datos
        texto(868, y, bpb, marca, ancla="rm")
        color = gris if mejora == "0,00%" else "#79dfac" if mejora.startswith("+") else "#ff8c90"
        texto(1152, y, mejora, dato, color, "rm")
    if pie:
        # La última fila se desvanece antes del contador.
        inicio = y + 24
        degradado = Image.linear_gradient("L").resize((1200, 60))
        imagen.paste("#090a10", (0, inicio - 60, 1200, inicio), degradado)
        lienzo.rectangle((0, inicio, 1200, imagen.height), fill="#090a10")
        texto(600, inicio + 36, pie, etiqueta, gris, "mm")
        lienzo.line([(587, inicio + 68), (600, inicio + 78), (613, inicio + 68)], fill=gris, width=3)
    imagen.save(ruta)


def discord(envios, ruta, combinada=None):
    base = envios["baseline"]["ponderado"]
    referencia = f"Referencia {base:.4f} BPB".replace(".", ",")
    filas = []
    if combinada is not None:
        tabla, pendientes = combinada
        referencia = "40 % público | 60 % privado"
        filas = [(n, a, piloto.mostrar(p), piloto.mostrar(o), piloto.mostrar(total))
                 for n, total, _, a, p, o in piloto.puestos(tabla[:11])]
    else:
        tabla = clasificacion(envios)
    for puesto, autor, d in (tabla[:11] if combinada is None else []):
        bpb = d["ponderado"]
        mejora = round((1 - bpb / base) * 100, 2)
        porcentaje = f"{mejora:+.2f}%".replace(".", ",") if mejora else "0,00%"
        filas.append((puesto, autor, f"{bpb:.4f}".replace(".", ","), porcentaje))
    pie = f"{len(filas)} de {len(tabla)} participantes" if len(tabla) > len(filas) else ""
    dibujar(ruta, referencia, filas, pie, combinada is not None)
    alt = [f"Minigolfo. {referencia}. Gana el BPB más bajo."]
    if combinada is not None:
        alt.append("Participante | Público | Privado | Total")
    for puesto, autor, *valores in filas:
        fila = f"{puesto}. {autor}  " + "  ".join(valores)
        if len("\n".join(alt + [fila])) > 1024:
            break
        alt.append(fila)
    if pie:
        alt.append(pie)
    if not filas:
        alt.append("Todavía no hay marcas válidas.")
    prefijo = f"{len(pendientes)} pendientes | " if combinada is not None else ""
    return {
        "allowed_mentions": {"parse": []},
        "content": f"{prefijo}[Ver la clasificación completa y los experimentos en GitHub](<{URL}/blob/main/leaderboard/LEADERBOARD.md>)",
        "embeds": [],
        "attachments": [{"id": 0, "filename": ruta.name, "description": "\n".join(alt)}],
    }
