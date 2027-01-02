# Prerregistro de E5F (frases de la #284 sobre llull-v6, #329)

Escrito el 2027-01-01T13:54:18Z. Autor: Neorichi.

## Qué se sabía al escribirlo

- Se conoce el examen de `e3` (0,935814, publicado en #330/#331) y el de `x0`.
- **No se conocen `e3_1p` ni `x1`.** A las 13:53 UTC, `e3_1p` estaba en curso y `x1` sin empezar. Este documento se escribe antes de leer cualquiera de los dos.

## Base

- La base es **#329 llull-v6** (Greg3001), con 0,933871:
  - pesos `Greg3001/minigolfo-llull-v6-s102@1acbd6fea46a6f03554872c79c8868ab9dbe4614`;
  - código `Greg3001/parametro-golfo@5c9dcfe94fb382b659e269307a7496e1a9285b9f`, carpeta `llull/llull_v6/`.
- Es Marea F (#325/#326, FranciscoAndreo) sin tocar sus pesos: 5 rutas en `ck_100`, `ck_075` con 4 rutas y mezcla en probabilidad 0,95/0,05.
- No se reentrena nada. No cambia ningún peso, ninguna tabla, ni el archivo ni el respaldo de Marea, ni Foco, ni las rutas, ni la mezcla.

## Regla de activación

- Sea Δ_F = BPB(`e3_1p`) − BPB(`x1`): es el efecto de las frases sobre la pila completa de picaro-v8, en una sola pasada. Los dos exámenes ya estaban en el prerregistro de E3.
- **Si Δ_F < 0, se hace E5F** (un examen). Si Δ_F ≥ 0, no se hace, y se publica que las frases no suman sobre la pila de V8.
- Es la regla de «las validadas se combinan después»: la pieza se valida sobre V8 y solo entonces se aplica a Marea.

## Receta (fija)

- Salida = `frases32_mezcla(ids, log p de la #329, índice, huecos = 1.024, profundidad = 32)`, en el modo fijo de la #284 y sin ningún parámetro ajustado, como en E3.
- **Un único cambio respecto a E3:**
  - las apariciones cuya continuación es un token especial (ids 0 y 1) no cuentan como coincidencia;
  - motivo: la lectura de Marea trata la salida como continuación dentro del texto y resta ln 256 a esos ids (#325, `lectura.py`), y las frases no deben devolverles masa;
  - se decide a priori, sin mirar ningún examen.
- El índice es el de las 500.000 filas de entreno. Se reconstruye al cargar y se comprueba con la huella de la #284/#296 (`d5337ee9…`).
- Con `e5f_frases_slots = 0`, el modelo es exactamente la #329.
- No se prueban otros huecos, otra profundidad, otros pesos ni otras rutas.

## Comprobaciones antes del examen

Pasan o no, y no ajustan nada. Si una falla por un error de código, se arregla el código y se repite, sin tocar la receta.

- **Identidad:** con 0 huecos, la salida coincide con la #329 en 2 filas de entreno. El criterio es el de E3: como mucho 4 veces el ruido de la #329 contra sí misma, y ≤ 1e-5 en log-probabilidad.
- **Prueba de la PR #149** sobre E5F y sobre la #329, en la misma prueba:
  - `future_diff` ≤ max(1e-5, 2 × el de la #329);
  - lote ≤ 5e-5;
  - logsumexp ≤ 1e-5.
- **Medida de FLOPs** con `FlopCounterMode` en esas mismas 2 filas.

## Examen y envío

- **Examen:** uno solo, en FP32, con lm-eval 0.4.13, `prefix_token_id=1` y la ventana de 1.000.
- **Envío:** solo si el BPB es **< 0,933871**, es decir, si mejora su base. Base #329, con un solo cambio.
- Si no mejora, se publica como resultado negativo y no se vuelve a examinar.
- `ck_010` a `ck_075` son los de la base, byte a byte, con sus bpb.

## Cuentas

- **FLOPs:** los 298.211.452.237.154.574 de la base, más todas las pasadas de las comprobaciones, medidas. El índice solo usa enteros y cuenta 0, como en la #284, V8 y la #325.
- **Tokens y filas repetidas:** cada pasada de 1.000 tokens sobre una fila de entreno suma 1.000 tokens y 1 fila repetida, sobre los 745.536.000 y 245.536 de la base.

## Riesgos declarados

- El archivo de frases largas de Marea («Marea Larga») ya recupera las apariciones por encima del tope de 128. Sobre V8, eso era casi todo lo que aportaban las frases en exclusiva, así que la ganancia puede ser mínima.
- FranciscoAndreo dice que eligió la base entre 15 candidatos completos. Si los mantenedores la excluyen, E5F cae con ella.

## Cambio (2027-01-01T13:57:45Z, antes de conocer `e3_1p`, `x1` o cualquier examen de E5F)

- **Qué cambia:** antes de E5F se examina **x0' = la #329 tal cual**, en el mismo entorno, como control.
- **Nueva regla de envío:** E5F se envía solo si **E5F < min(0,933871; x0')**.
- **Por qué:** la ganancia esperada es del orden de 0,01 mBPB, igual que una diferencia de entorno. Sin el control, una diferencia así podría dar por buena una ganancia que no existe.
- **Qué no cambia:** la receta, la regla de activación, las comprobaciones y las cuentas.
