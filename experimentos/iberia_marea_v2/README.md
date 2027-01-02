# Iberia Marea Rutas Foco Plus F

Marea aprende cuándo recurrir a una continuación que ha visto en el corpus. La red recibe las estadísticas disponibles **antes de leer la fila** y una señal de si la memoria acertó la predicción anterior. El índice de cada corte queda congelado. La inferencia no accede al dataset, no compila extensiones y no comparte información entre ejemplos.

## Datos y modelo

Se utiliza el primer fichero de [rubenfb23/parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285), en orden, sin barajar. Cada fila tiene 1.001 tokens para 1.000 predicciones. Se recorren las primeras 500.000 filas y se vuelve a la fila cero para completar el cómputo. El entrenamiento parte de una inicialización aleatoria. El código procede en parte de NS5 y Alberti v4. Las fuentes y sus licencias figuran en [NOTICE](NOTICE) y [NOTICE-ns5](NOTICE-ns5).

- El tronco tiene 18 capas de ancho 512. Usa atención GQA de seis cabezas de consulta y dos de clave/valor, un experto compartido y selección dispersa de expertos por token. Combina Canon, Soft-XSA, tablas léxicas, Engram, morfología, dos distribuciones generativas y ramas de copia.
- El optimizador usa NorMuon con seis iteraciones de Polar Express en las matrices del tronco y los expertos, según la adaptación de Golfo-Titán v5 de Javipercor ([aviso](NOTICE-titan5)), AdEMAMix selectivo y AdamW. El lote tiene 48 filas. Se acumulan gradientes antes de actualizar la red. Se guarda en cada corte la media móvil exponencial con tasa `max(10/(paso + 9), 0.002)`. Los pesos sin promediar del final solo se guardan para diagnóstico.
- La ponderación por lengua y fuente sigue tres fases. Además de su uso para la ponderación y el balance de carga, las etiquetas permiten construir ocho histogramas de frecuencias en cada prefijo. El módulo de inferencia recibe los ID del tokenizador oficial.

### Dos vías residuales

Se mantiene un segundo vector por token, inicializado con la misma entrada. Una proyección por bloque produce diez controles que determinan las lecturas, dos rotaciones y las contribuciones de la atención y de los expertos. La primera vía empieza con la suma habitual del experto compartido y los enrutados. La segunda recibe un cuarto de su diferencia. Ambas se mezclan mediante rotaciones de Cayley y una lectura final aprendida. Las pruebas comparan la primera vía en la inicialización con la red de una sola vía bajo los mismos pesos, y comprueban conservación de norma en las rotaciones, gradientes y recarga.

La referencia de los dos flujos y el arranque rápido de la EMA es [Pícaro V5 de ArthurOstapenko](https://github.com/cervanteslabs/parametro-golfo/pull/280). La parametrización de la diferencia y el controlador conjunto son propios. Los productos de la proyección entran en la medición de FLOPs y se reservan otras 192 operaciones por canal, capa y token para la mezcla y sus gradientes.

### Recuperación causal

1. [marea.cpp](marea.cpp) agrupa las ocurrencias por trigrama y conserva su orden cronológico. Para cada contexto consulta hasta las 128 observaciones más recientes de **filas anteriores**. No cruza marcadores de documento. Las consultas de una fila preceden a la inserción de sus propias continuaciones. Tras completar la primera vuelta, [prepare.py](prepare.py) permite reutilizar un índice de las 500.000 filas ya vistas para las repeticiones. En cada consulta se excluye el bloque de 1.024 filas al que pertenece la fila consultada. El constructor calcula de antemano el registro de las primeras 280.000 filas con esa exclusión. El entrenamiento solo lee las 242.080 repeticiones reales después de agotar las filas únicas.
2. Los sufijos de longitud 3, 4 y 5 se comparan exactamente. Las extensiones a 6, 8 y 12 usan etiquetas compactas y admiten colisiones. El historial puede contener más de una continuación. Se conservan el número de coincidencias, el apoyo a la continuación reciente y los aciertos del objetivo por orden, además de la propuesta del sufijo más largo.
3. [modeling_marea.py](modeling_marea.py) aprende los pesos de mezcla a partir del estado neuronal, las ramas de copia, el apoyo y la probabilidad generativa de la propuesta. Los aciertos del objetivo actual solo se usan para la pérdida. Para la siguiente posición se desplazan un paso, cuando el token ya forma parte de la entrada. Se reinicia la señal en el límite del documento. La pérdida principal es 60 % de la mezcla y 40 % de la red, además de los términos auxiliares.
4. [package.py](package.py) construye el índice de cada corte solo con su prefijo de filas distintas. El paquete intermedio tiene dos fragmentos safetensors, uno para la red y otro para el índice. La evaluación en FP32 despacha las rutas en bloques de 64 sin límite de capacidad por experto. Ningún token se descarta.

### Segunda vuelta y atención

Se agrupan las secuencias por documento dentro de cada fila para aplicar atención causal de longitud variable durante el entrenamiento. Las posiciones y las demás ramas conservan el esquema de la red. Se valida la atención segmentada contra un cálculo con máscara explícita, tanto en el pase directo como en los gradientes. El modelo publicado usa la máscara explícita en FP32.

Al acercarse a la segunda vuelta se introduce progresivamente una regularización inspirada en [Golfo-Titán v5](https://github.com/cervanteslabs/parametro-golfo/pull/269). Afecta a las tablas léxicas, a la contribución de los expertos y a los objetivos que el modelo ya predice con mucha confianza. Solo se aplica en entrenamiento.

### Construcción del modelo publicado

[interpolar.py](interpolar.py) usa en el último corte los parámetros de las EMA del 100 % y el 75 % de esta ejecución con pesos fijos 0,8 y 0,2. Se incluyen los de la compuerta, y se conservan los búferes del 100 %. Se sigue la idea de [fj-blanco](https://github.com/cervanteslabs/parametro-golfo/pull/254) y [VictorUceda](https://github.com/cervanteslabs/parametro-golfo/pull/274). Cada corte anterior utiliza su propia EMA.

[vocabulario.py](vocabulario.py) genera el tercer fragmento a partir del tokenizador y las filas únicas del corte. Incluye restricciones de BPE y UTF-8, continuaciones de palabras observadas e histogramas por lengua y fuente. [embalar.py](embalar.py) añade este fragmento y adjunta [lectura.py](lectura.py) al módulo de modelado. El paquete se carga sin acceso al corpus ni a una base de datos externa.

El lector `low_r0.4` calcula una mezcla finita de distribuciones normalizadas. Modula las contribuciones de la memoria, la copia y la grafía, la temperatura y las frecuencias del dominio. Cada predicción solo actualiza los pesos de mezcla para las posiciones siguientes, una vez conocido el token. La evidencia se reinicia al comienzo de la ventana y tras un separador. Las restricciones del tokenizador y los dos símbolos especiales reciben una penalización finita de log(256) antes de aplicar la temperatura. La inferencia no usa la lengua ni la fuente de la muestra. Estas ideas amplían el enfoque de [Baciyelmo v2](https://github.com/cervanteslabs/parametro-golfo/pull/264).

Las ocho combinaciones de recuperación y copia, cinco temperaturas inversas, dos pesos de presencia y nueve perfiles de frecuencias forman 720 distribuciones. Se construyen en dos recorridos de la salida de una misma red. Se acumula la evidencia de los tokens anteriores con potencia 0,4. Las distribuciones se reinician en cada documento o ventana. La selección de la lectura se hizo con cortes tempranos, usando 1.600 filas de desarrollo de los índices [460.000, 480.000) y otras 1.600 de confirmación de [480.000, 500.000). Para cada control se usaron pesos e índices de un prefijo anterior. En las ejecuciones completas las 500.000 filas se recorren en su orden original.

### Qué recupera Marea Larga

Una frase poco frecuente puede acabar en un trigrama muy común. Si se conservan solo las últimas 128 apariciones del trigrama, se pierde esa frase. [larga.cpp](larga.cpp) recupera las observaciones anteriores que cuentan con al menos ocho tokens válidos de contexto y una continuación distinta de los dos símbolos especiales. Para cada prefijo reconstruye el mismo orden cronológico que el índice principal. El corte del 100 % tiene 112.008.161 observaciones adicionales. Cada una ocupa 12 bytes, con una firma de 48 bits y el ID de la continuación en un entero de 64 bits, y cinco etiquetas de seis bits en un entero de 32 bits. Las firmas pueden colisionar. En una auditoría sobre varios prefijos apareció un voto con una firma compartida por dos secuencias de ocho tokens distintas. Al reconstruir desde el corpus los historiales completos de ambos trigramas, coincidieron todos los votos. El auditor rechaza cualquier observación sin justificar. La consulta en inferencia puede mezclar esas continuaciones.

[archivo.py](archivo.py) comprueba el número de trigramas y de apariciones recientes contra el corte y añade dos tensores al tercer fragmento. El modelo no necesita posiciones de corpus ni ficheros auxiliares. La consulta divide el intervalo de cada firma en hasta 128 muestras equiespaciadas. Conserva todas las propuestas de la máxima longitud disponible entre 8, 10, 12, 16, 22 y 32. Las continuaciones votan con la misma ponderación.

Sea `q` la distribución del lector anterior, `r` la distribución de los votos, `n` su número y `k` la longitud coincidente. Si no hay votos se devuelve `q`. En otro caso se usa `(1−w)q + wr`. El cálculo utiliza logaritmos naturales y solo eventos ya observados en la ventana y el documento.

1. Se suma la sorpresa según `q` de los últimos `k` tokens observados y se añade `log(n / (1000 × filas_distintas))`. Se limita el resultado `S` a [−14, 12].
2. Para cada una de las últimas 32 transiciones ya observadas con propuesta se calcula `log(0,9 + 0,1 × r(y)/q(y))` y se limita a [−0,11, 4]. Su suma `H` queda entre −3 y 6. El último token observado puede contribuir al contexto de la predicción siguiente.
3. El peso es `min(0,93, sigmoid(0,30 S + 0,30 min(k−4, 20) − 3,3 + 0,50 H))`. El archivo y esta regla carecen de parámetros entrenables. [test_larga.py](test_larga.py) incluye una referencia secuencial, perturbación del futuro y una comparación del constructor con el historial íntegro de un ejemplo sintético.

La idea de usar la sorpresa para decidir cuándo recuperar frases está inspirada en [CalvoSeko](https://github.com/cervanteslabs/parametro-golfo/pull/283), [VictorUceda](https://github.com/cervanteslabs/parametro-golfo/pull/295) y [Neorichi](https://github.com/cervanteslabs/parametro-golfo/pull/296). El índice y la fórmula son propios.

[auditar_archivo.py](auditar_archivo.py) comprueba además la construcción con datos reales. Selecciona de forma determinista hasta 256 trigramas que saturan el índice en el primer o último corte. Reconstruye sus historiales completos desde las filas de entrenamiento y comprueba por separado las 128 observaciones recientes en orden, y el multiconjunto de firmas, extensiones y continuaciones anteriores en cada prefijo. Elige la muestra después de construir los índices y solo escribe recuentos en el informe. Esta prueba no modifica el modelo.

### Respaldo de Marea Plus

Cuando el archivo de ocho tokens no encuentra contexto, [respaldo.cpp](respaldo.cpp) y [completar.py](completar.py) permiten consultar de nuevo las observaciones que quedaron fuera de la memoria principal. Se utiliza un directorio de trigramas con los registros de cada grupo ordenados por sufijo y continuación. Los tokens cuarto a sexto se comparan exactamente. Para el séptimo se usa una etiqueta de siete bits que admite colisiones. Una búsqueda binaria identifica los intervalos correspondientes a cinco, seis y siete tokens. Se toman hasta 128 continuaciones equiespaciadas del intervalo más largo que tenga apoyo. El índice final contiene 112.677.449 registros y 396.130 trigramas. Los ejemplos se usan tal como aparecen en el prefijo, sin texto ni posiciones de corpus almacenados en el índice.

El respaldo conserva la fórmula de Marea Larga con su propia evidencia de 32 transiciones. Cambian dos entradas. La longitud está entre cinco y siete, y la distribución de referencia incluye el archivo de frases largas. Las propuestas de respaldo no actualizan el historial en posiciones con coincidencia larga. [test_respaldo.py](test_respaldo.py) comprueba el empaquetado con historias sintéticas, la selección por longitud, las colisiones, la prioridad de las frases largas y la independencia del futuro. La auditoría de historiales reales también comprueba estos registros.

### Selección y alcance

El lector inicial y la interpolación se fijaron antes del primer examen de Marea. El archivo de frases se estudió después de disponer de resultados del lector inicial. Se compararon 36 fórmulas en una copia de la red A al 50 % y 1.600 filas reservadas del entrenamiento en [420.000, 440.000). Se fijó la fórmula anterior y se comprobó en la red B al 50 % sobre otras 1.600 filas en [440.000, 460.000) y en C al 50 % sobre 1.200 filas en [410.000, 420.000). Cada prefijo y su memoria terminaban antes de la ventana estudiada. En todos los casos se usaron ocho estratos de lengua y fuente. Ninguna de estas medidas de desarrollo constituye una puntuación del examen.

- Diseño. El cambio es de -1,951 mBPB en el conjunto de desarrollo. Mejoran 4 de los cuatro idiomas.
- Confirmación. El cambio es de -1,621 mBPB en el conjunto de desarrollo. Mejoran 4 de los cuatro idiomas.
- Réplica. El cambio es de -1,594 mBPB en el conjunto de desarrollo. Mejoran 4 de los cuatro idiomas.

Se exigió una mejora de al menos 0,10 mBPB, un intervalo de confianza pareado del 95 % por debajo de cero y mejoras en tres lenguas como mínimo. Se aplicó la misma regla en todos los cortes. La selección final compara el BPB ponderado del examen entre ejecuciones completas. No se usaron tokens del examen para construir las tablas, ajustar los pesos ni elegir los coeficientes.

Se estudió el respaldo en las mismas ventanas de desarrollo que Marea Larga. Se eligió entre 72 alternativas en A y se volvió a medir una sola regla en B y en C. Las muestras de confirmación están separadas de la de diseño, aunque ya se habían usado para evaluar la ampliación anterior. Se aplicó el respaldo al entrenamiento con menor BPB final entre las ejecuciones de Marea Larga. Los cambios de desarrollo en A, B y C respecto a Larga fueron −0,220 / −0,231 / −0,219 mBPB. La misma red con el lector Larga da 0,934601 BPB en el examen.

### Foco en el corte final

Tras la interpolación se congelan todos los parámetros anteriores. El módulo [Foco](foco.py) compara las 32 continuaciones de mayor probabilidad. Proyecta los embeddings de la red, la cabeza de salida y la morfología. Cada continuación se compara con el promedio de la lista y con sus alternativas más próximas. La afinidad combina forma escrita, similitud de los embeddings y probabilidad. Se añaden los aportes de las cuatro fuentes, la frecuencia y la distancia a apariciones anteriores. La corrección de logit está acotada entre −1,5 y 1,5. Se resta el cambio del logaritmo de la suma de exponenciales dentro de la lista. Su masa total se conserva y la cola queda intacta.

El antecedente de la redistribución sobre candidatos es [Pícaro V7 de ArthurOstapenko](https://github.com/cervanteslabs/parametro-golfo/pull/302). Aquí se implementa una comparación por promedios ponderados y una única continuación secuencial. Los pesos iniciales de la salida son cero. El lector empieza como una identidad.

Se recorren una sola vez las filas [242.080, 245.536) de la segunda vuelta, inmediatamente después de la red principal. Esas filas se vieron en la primera época. Para evitar coincidencias con la propia fila, [excluir.py](excluir.py) reconstruye todos los índices y las estadísticas de grafía y dominio tras quitar las 3.456 filas. Se mantienen los límites entre filas. Al congelar el ajuste se recuperan las tablas originales de las 500.000 filas de la primera vuelta. Las cuatro evaluaciones intermedias conservan sus pesos y sus índices.

[secuencial.py](secuencial.py) aplica AdamW en 1.728 lotes de dos filas, con semilla 103, betas 0,9 y 0,98, decaimiento de peso 0,04 y norma de gradiente limitada a 0,10. La tasa sube a 0,0016 en 48 pasos y baja por coseno a 0,0002. La EMA usa el máximo de 1/paso y 0,01. El peso de la pérdida de cada fila depende de la lengua y la fuente. Estos metadatos nunca se proporcionan al predictor.

Se escogió la mejor trayectoria completa antes de este único ajuste. Se registró su pérdida con la EMA antes de actualizar en cada lote. El criterio fijado exigía reducir 0,15 mBPB en la segunda mitad, con mejora en al menos tres lenguas y un intervalo del 95 % bajo cero. El cambio observado fue de -0,764841 mBPB, IC [-0,844603, -0,693012] mediante 4.000 remuestreos pareados por lengua y fuente. Es una medida de entrenamiento sobre filas repetidas. El examen por separado pasó de 0,934511 a 0,934263 BPB.

### Tres rutas de inferencia en el corte final

Se aplica la receta de [VictorUceda, #304](https://github.com/cervanteslabs/parametro-golfo/pull/304) y [#306](https://github.com/cervanteslabs/parametro-golfo/pull/306) con una implementación independiente. [rutas.py](rutas.py) mezcla las probabilidades finales. En cada capa se ordenan los expertos por su puntuación con el sesgo de balanceo. Las contribuciones se ponderan con la sigmoide de la puntuación original y se renormalizan dentro de cada ruta.

| Expertos por capa | Peso | Parámetros activos por token |
|---|---:|---:|
| Los 8 primeros | 0,50 | 65.595.538 |
| Los 7 primeros y el de rango 9 | 0,25 | 65.595.538 |
| Los 9 primeros | 0,25 | 67.954.834 |

Cada ruta vuelve a calcular la distribución completa a partir de la misma entrada, sin compartir historiales. El corte final necesita tres pasadas de la red. Todos los tensores permanecen idénticos. En los cuatro cortes anteriores el código de inferencia también queda intacto. Los controles sintéticos comprueban las tres rutas contra productos explícitos por experto y la mezcla frente a una suma directa de probabilidades.

Con una sola pasada se obtuvo 0,934263 BPB y con tres se obtuvo 0,934005 BPB. El cambio es de −0,258 mBPB en esta ejecución. El examen final pasó de 554 a 1617 segundos con lote 1. Se aplicó la fórmula publicada sin ajustar sus pesos ni probar una rejilla de alternativas. Este cambio solo afecta a la inferencia. Las cifras de activos y FLOPs de entrenamiento se mantienen.

## Reproducción desde la raíz

Se ha probado con Linux, una RTX 5090 de 32 GB, Python 3.12.16, PyTorch 2.14.1+cu130 y Triton 3.8.0. El entrenamiento requiere una instalación CUDA con `torch.nn.functional.grouped_mm`. El constructor usa C++17 y OpenMP. Para entrenar y empaquetar en un único equipo conviene reservar 160 GB de disco y 30 GiB de RAM. Las sumas en GPU pueden cambiar ligeramente entre versiones y ejecuciones.

Con PyTorch y Triton instalados, preparar el entorno y los datos una vez.

```bash
python -m pip install 'transformers==4.57.6' 'lm_eval[hf]==0.4.13' 'datasets==4.4.2' \
  'huggingface_hub==0.36.2' 'numpy==2.6.0' 'pyarrow==27.0.0' 'safetensors==0.8.0'
D=experimentos/iberia_marea_v2
C=resultados/marea/cache
mkdir -p "$C"
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
g++ -std=c++17 -O3 -march=native -fopenmp "$D/marea.cpp" -o "$C/marea"
MAREA_BUILDER="$C/marea" python "$D/test_marea.py"
python "$D/test_integrity_w7.py"
python "$D/test_segmented.py"
python "$D/test_interpolar.py"
python "$D/test_lectura.py"
g++ -std=c++17 -O3 -march=native -fopenmp "$D/larga.cpp" -o "$C/larga"
LARGA_BUILDER="$C/larga" python "$D/test_larga.py"
g++ -std=c++17 -O3 -march=native -fopenmp "$D/respaldo.cpp" -o "$C/respaldo"
RESPALDO_BUILDER="$C/respaldo" python "$D/test_respaldo.py"
python "$D/prepare.py" --cache-dir "$C" --builder "$C/marea" --replay
```

[prepare.py](prepare.py) comprueba el SHA-256 del tokenizador, del primer fichero de datos al descargarlo, de las matrices de tokens, lenguas y fuentes y de los 10 GB del registro cronológico. En caso de fallo de verificación, revisar los ficheros antes de reutilizar la caché.

### Entrenamiento de referencia

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=resultados/marea/red-s102
H=resultados/marea/hf-s102
P=resultados/marea/modelo-s102
python -u "$D/train.py" --out "$R" --cache-dir "$C" --preset alberti_v4_b_moe128g \
  --seed 102 --max-rows 742080 --wrap-rows 500000 --batch 48 --micro 8 \
  --cuts 10,25,50,75,100 --ademamix --ema-rate 0.002 --expert-ns-iters 6 \
  --memory-stats "$C/memory/train.bin" --save-raw-ck100 \
  --replay-stats "$C/memory/repeat.bin" --cfg neural_aux=0.4 --cfg moe_experts=160 --cfg moe_expert_dim=128 --cfg moe_topk=8 --cfg moe_shared_dim=512 --cfg paired_residual=True --polar-express --segmented --regularize-repeat --fast-ema --lr-matrix 0.011
```

Se usan 160 expertos de ancho 128, top 8, un experto compartido de ancho 512 y 15.460 pasos. Se repiten 242.080 filas. Las copias de recuperación se guardan entre pasos completos. Para reanudar, repetir el comando con la misma receta y directorio. Un estado de recuperación contiene objetos de Python y solo debe leerse si se generó localmente. Los modelos distribuibles usan exclusivamente safetensors.

Se puede repetir el recuento de bloques causales con [check_tiles.py](check_tiles.py). El control recorre las columnas de claves y calcula el primer bloque de consultas al que afecta cada una. Comprueba los recuentos con los segmentos reales de toda la ejecución, incluidas las repeticiones, y comprueba el límite tras la interpolación.

```bash
python "$D/check_tiles.py" --tokens "$C/shard_0_tokens.uint16" "$R/receta.json"
```

### Empaquetado y controles

```bash
python "$D/package.py" --tokens "$C/shard_0_tokens.uint16" --builder "$C/marea" \
  --indices "$C/indices" --run "$R" --out "$H"
python "$D/check_prefix.py" --tokens "$C/shard_0_tokens.uint16" \
  --stats "$C/memory/train.bin" --indices "$C/indices" --rows 74208 185520 371040
python "$D/vocabulario.py" --cache-dir "$C" --indices "$C/indices" --base "$H"
python "$D/archivo.py" --tokens "$C/shard_0_tokens.uint16" --builder "$C/larga" --indices "$C/indices" --base "$H"
python "$D/completar.py" --tokens "$C/shard_0_tokens.uint16" --builder "$C/respaldo" --indices "$C/indices" --base "$H"
python "$D/auditar_archivo.py" --tokens "$C/shard_0_tokens.uint16" --indices "$C/indices" --rows 74208 185520 371040 500000 --out "$C/control-archivo.json"
python "$D/embalar.py" --base "$H" --indices "$C/indices" --out "$P" --profile low_r0.4
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python "$D/verify_hf.py" "$P/$ck" "$P/controles/$ck.json" --reader "$D/lectura.py" \
     --tokens "$C/shard_0_tokens.uint16"
done
```

Para empaquetar un subconjunto en una carpeta sin ese corte, usar por ejemplo `--cuts 10,25`. Los controles comprueban el mapeo de tensores, la carga local de código revisado, la normalización, la NLL, la independencia del futuro y del lote y el efecto de la memoria. Los índices finales comparten los datos de las 500.000 filas. Los tres primeros usan 74.208, 185.520 y 371.040 filas.

### Continuación secuencial

Conservar las variables del apartado anterior. Usar una ruta nueva para el ajuste. Se volvió a medir el paquete completo con el mismo examen que la red de partida. Si el diagnóstico de entrenamiento no supera los criterios fijados, el empaquetador se detiene.

```bash
set -e
U=resultados/marea/ajuste
mkdir -p "$U"
FOCO_TOKENIZER="$C/tokenizer.json" python "$D/test_foco.py"
python "$D/test_secuencial.py"
python "$D/coste_foco.py" --model "$P/ck_100" --summary "$R/resumen.json" --out "$U/cuenta.json"
python "$D/excluir.py" --cache "$C" --summary "$R/resumen.json" --out "$U/exclusion" --builder "$C/marea" --long-builder "$C/larga" --short-builder "$C/respaldo"
python "$D/secuencial.py" --model "$P/ck_100" --cache "$C" --summary "$R/resumen.json" \
  --index "$U/exclusion" --budget "$U/cuenta.json" --out "$U/ajuste"
python - "$P" "$D" "$U" <<'PY'
import hashlib, json, sys
from pathlib import Path
p, d, u = map(Path, sys.argv[1:])
sys.path.insert(0, str(d))
from enfocar import combine
from embalar import module
def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
manifest = {}
for ck in ("ck_010","ck_025","ck_050","ck_075","ck_100"):
    assert json.loads((p/"controles"/(ck+".json")).read_text())["ok"]
    manifest[ck] = {f.name:digest(f) for f in (p/ck).iterdir() if f.is_file()}
(p/"huellas.json").write_text(json.dumps(manifest, indent=2))
code = module(d/"modeling_marea.py", d/"lectura.py")
(u/"esperado.py").write_bytes(combine(code, (d/"foco.py").read_bytes()))
PY
python "$D/enfocar.py" --parent "$P" --trial "$U/ajuste" --summary "$R/resumen.json" --out "$U/modelo"
P="$U/modelo"
python "$D/verify_hf.py" "$P/ck_100" "$P/controles/ck_100.json" --model-code "$U/esperado.py" \
  --tokens "$C/shard_0_tokens.uint16"
```

### Aplicación de las tres rutas

[enrutar.py](enrutar.py) genera el módulo del último corte a partir de las fuentes revisadas. El código de entrenamiento conserva su ruta habitual.

```bash
python "$D/test_rutas.py"
Q="$P-rutas"
python "$D/enrutar.py" --base "$P" --out "$Q" --focus "$D/foco.py"
python - "$P" "$D" "$Q" <<'PY'
from pathlib import Path
import sys
p, d, q = map(Path, sys.argv[1:])
sys.path.insert(0, str(d))
from enrutar import transform
src = (p/"ck_100"/"modeling_marea.py").read_bytes()
expected = transform(src, (d/"rutas.py").read_bytes(), True)
assert expected == (q/"ck_100"/"modeling_marea.py").read_bytes()
(q/"esperado.py").write_bytes(expected)
PY
python "$D/verify_hf.py" "$Q/ck_100" "$Q/controles/ck_100.json" --model-code "$Q/esperado.py" \
  --tokens "$C/shard_0_tokens.uint16"
P="$Q"
```

### Examen oficial

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$P" \
  --salida "$R/examen" --device cuda:0 --batch-size 1 \
  --model-args-extra trust_remote_code=True,dtype=float32
```

El evaluador fija el prefijo 1. La ventana es de 1.000 tokens. Se evalúan los 600 documentos de la versión 1.2 y se pondera el BPB de ES, CA, GL y EU por 0,4/0,2/0,2/0,2. Los estudios de desarrollo emplean el primer fichero de entrenamiento. El examen solo sirve para puntuar.

## Presupuesto

[flops_audit_w7.py](flops_audit_w7.py) mide el cálculo de la red y su retropropagación en el camino equivalente con productos explícitos. Separa el coste por fila del coste por microlote con medidas de una y dos filas. Incluye el trabajo de los expertos elegidos, proyecciones de memoria, convoluciones, optimizador, EMA, índices y reservas para operaciones elemento a elemento. Para la atención se cuentan los bloques causales de cada segmento real incluidos los de las filas repetidas, incluyendo la diagonal y los bloques parciales completos. Para cada longitud se toma el máximo del pase directo entre las teselas de 128 × 128, 64 × 128, 128 × 64 y 64 × 256. En el inverso se toma el máximo entre 128 × 128 y 64 × 128 y se incluye el recálculo de QK. La receta muestra además el caso cuadrado sin segmentación. El constructor del índice ordena y agrupa enteros en CPU sin pasos de optimización. El coste de evaluación se informa aparte.

El recuento 6ND activo incluye las filas consultadas en las tablas léxicas y de Engram, todos los parámetros de morfología y las tablas de valor completas. Cada entrada de las tablas de consulta que no se lee queda fuera del recuento activo. La receta guarda también una sensibilidad que asigna todas las filas de esas tablas a todos los tokens. Esa convención superaría el límite. El índice congelado se declara en el total de elementos de los safetensors. No tiene gradientes ni se multiplica entero por cada token.

Antes de la continuación, la red tiene 713.438.930 parámetros aprendidos y 65.558.098 activos por token. Con 742.080.000 objetivos, 6ND activo da 291.896.120.183.040.000 FLOPs. La estimación con atención segmentada y reservas da 296.483.450.096.837.784 FLOPs. Al máximo de ambas cuentas se añaden 2.140.316.790 FLOPs, tres por parámetro, por la interpolación final. El subtotal antes del ajuste es **296.483.452.237.154.574 FLOPs** con un límite de 300.000.000.000.000.000.

Para el estudio de los lectores se usan copias de cortes tempranos sin actualizar sus pesos. Los índices, la grafía y los histogramas se obtienen mediante recuentos y operaciones enteras. La mezcla de lectura es una operación de inferencia. Las medidas del entrenamiento corresponden a una sola ejecución.

### Cómputo de la continuación

[coste_foco.py](coste_foco.py) cuenta productos sobre una fila sintética de 1.000 objetivos, con la misma forma en todo el ajuste. La medida incluye el pase en FP32 de la red, el relleno de los expertos y la atención cuadrada, el lector de 720 configuraciones, las dos pasadas de la cabeza pequeña y su retropropagación. Se midieron 238.075.382.400 FLOPs por fila. Se imputan 500.000.000.000 por fila, incluidos 261.924.617.600 para operaciones elementales, reducciones, comparaciones, actualizaciones AdamW y EMA y trabajo auxiliar. Los índices se reconstruyen con enteros en CPU.

El ajuste suma 1.728.000.000.000.000 FLOPs y 37.440 parámetros aprendidos. El modelo completo tiene 713.476.370 parámetros aprendidos y 65.595.538 activos por token. Hay 745.536.000 objetivos, con 245.536 repeticiones. La cota 6ND de 293.423.010.110.208.000 cobra la nueva cabeza en todas las posiciones. Se declara el máximo de esa cota y los 298.211.452.237.154.574 FLOPs operativos, **298.211.452.237.154.574 FLOPs**. El cómputo proporcional de los cuatro cortes previos queda en 9,942 / 24,855 / 49,710 / 74,565 % tras la continuación y se redondea al porcentaje más próximo.

## Resultados de la ejecución

El entrenamiento usó NVIDIA GeForce RTX 5090 + NVIDIA GeForce RTX 4070 y acumuló 6,07795 horas de GPU, a 34072,9 objetivos por segundo, con 30,77 GB de memoria máxima asignada. Se evaluó en una NVIDIA GeForce RTX 4070 con PyTorch 2.11.0+cu128, FP32 y lote de una ventana. Cada corte se midió en los 600 documentos, sin ajustar el modelo con el examen. El evaluador registró 1617 segundos para el último corte y 63,1 minutos para los cinco en total. Son los tiempos de lm-eval y dependen del equipo. [JSON filtrado del corte final](results_ck_100.json).

| Corte | Objetivos | ES | CA | GL | EU | BPB ponderado |
|---|---:|---:|---:|---:|---:|---:|
| ck_010 | 74.208.000 | 1,022814 | 1,141322 | 1,192765 | 1,305805 | 1,137104 |
| ck_025 | 185.520.000 | 0,941549 | 1,039772 | 1,093260 | 1,189691 | 1,041164 |
| ck_050 | 371.040.000 | 0,893661 | 0,980976 | 1,034148 | 1,119317 | 0,984353 |
| ck_075 | 556.560.000 | 0,869988 | 0,949195 | 1,002901 | 1,080473 | 0,954509 |
| ck_100 | 745.536.000 | 0,853846 | 0,926605 | 0,980456 | 1,055272 | 0,934005 |

En las pruebas de [verify_hf.py](verify_hf.py) de los cinco cortes, la máxima diferencia de logprobabilidad al cambiar el futuro, truncar la entrada, cambiar el lote, cambiar su orden o repetir una consulta fue 0. El corte final contiene 713.476.370 parámetros aprendidos, 615.454.578 enteros del índice principal, 54.141.452 elementos de grafía y frecuencias, 224.016.322 enteros del archivo de frases, 113.469.709 enteros del índice de respaldo y 861.851 elementos en otros búferes. El total que cuenta el verificador es 1.721.420.282.

El cambio frente a [Marea B, #311](https://github.com/cervanteslabs/parametro-golfo/pull/311), que obtuvo 0,938060409 BPB, es de −4,0552 mBPB en esta ejecución. Se mantienen la compuerta de memoria y el lector de partida de [#310](https://github.com/cervanteslabs/parametro-golfo/pull/310). La arquitectura procede de NS5 ([#251](https://github.com/cervanteslabs/parametro-golfo/pull/251)). Una única semilla del tronco limita la comparación. Para evaluar, cada ruta reutiliza una pasada de la red y calcula varias distribuciones de salida. Esto añade coste de inferencia y memoria para el índice. Los sufijos compactos pueden colisionar y el modelo puede reproducir fragmentos de sus datos de entrenamiento.
