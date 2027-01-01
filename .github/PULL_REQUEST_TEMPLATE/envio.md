<!-- Envío al leaderboard histórico. Título sugerido: [2027-S01] nombre: qué cambia -->

## Qué aporta

<!-- Una o dos frases. -->

## Cambios respecto a la base

Base: <!-- baseline, #N de la PR de origen (también abierta) o SEMANA/nombre. Coincide con base en envio.json -->

| Qué cambia | En la base | En este envío |
|---|---|---|
|  |  |  |

## Run y parámetros

- Autores (usuarios de GitHub):
- Carpeta: `leaderboard/envios/SEMANA/nombre/`
- PR de código:
- Código (commit): <!-- URL con SHA completo, igual que codigo en envio.json -->
- Pesos (Hugging Face):
- Comando de entrenamiento:
- Filas repetidas (0 si no pasas de 500.000 filas):

## Resultados

| | Base | Este envío |
|---|---:|---:|
| BPB ponderado |  |  |
| Parámetros |  |  |
| FLOPs |  |  |

## Qué has aprendido

<!-- También lo que no ha funcionado y por qué crees que mejora o empeora. -->

## Comprobaciones

- [ ] `python leaderboard/generar.py --comprobar` da el envío por válido.
- [ ] La PR solo añade mi carpeta.
- [ ] He usado como máximo las primeras 500.000 filas del dataset común, en orden, y no he usado el examen para entrenar.
- [ ] La revisión pública contiene los cinco directorios ck_NNN en la raíz, cada uno con configuración, tokenizador oficial, pesos y módulos necesarios.
