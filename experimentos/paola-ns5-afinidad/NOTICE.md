# paola-ns5-afinidad

Copyright 2027 Neorichi. Apache-2.0.

Esta carpeta aplica, sin cambios, la lectura Afinidad léxica de FranciscoAndreo (#371, commit 95fb29514f2391ca69b131332a78bbf9258ff51e, Apache-2.0) al ck_100 de paola-ns5 (Neorichi), que es un reentreno de Paola Conjunta (pablosanchezcontento-afk, #363/#364) sobre UltraGolfo-v9 (ikergarcia1996, #347/#348). Los ficheros `asociar.cpp`, `base.json`, `comprobar.py`, `construir.py`, `indices.json`, `indices.py`, `lectura.py`, `tema_orden.py`, `test_lectura.py`, `LICENSE.nanochat` y `README_afinidad_lexica.md` son los de FranciscoAndreo, byte a byte. `comprobar_tol2e5.py` es `comprobar.py` con una sola línea cambiada (la tolerancia, véase PRERREGISTRO.md). `vast/afinidad_ns5.sh` y README.md son de Neorichi.

El aviso original de la #371 se conserva a continuación, sin cambios.

---

# Procedencia y licencias

[UltraGolfo-v9](https://huggingface.co/Iker/UltraGolfo-v9/tree/f003b871168cd37eb29661634ef011f84589d396) es obra de [ikergarcia1996](https://github.com/ikergarcia1996). Tanto los pesos como la red, las compuertas y los índices de n-gramas y frases proceden de su publicación bajo Apache-2.0. El [código original](https://github.com/ikergarcia1996/parametro-golfo/commit/a06bb93d63ec33ae65574a2a6de17adb14f2cbd1) corresponde a [#347](https://github.com/cervanteslabs/parametro-golfo/pull/347) y el entrenamiento y los cortes a [#348](https://github.com/cervanteslabs/parametro-golfo/pull/348).

FranciscoAndreo aporta la lectura Afinidad léxica, sus tablas adicionales, el ensamblado y las pruebas. No se modifica ningún peso aprendido. Los cuatro primeros cortes se conservan íntegros. En el quinto cambian `config.json` y `modeling_golfo_ultra.py`, y se incorpora `soporte.safetensors`. El módulo modificado lleva un aviso en la cabecera. Los cambios se distribuyen bajo la misma [licencia Apache-2.0](LICENSE).

La base reconoce los trabajos de Iznardo y Neorichi sobre Alberti y expertos finos (#193, #212), de pablosanchezcontento-afk sobre n-gramas (#267), de CalvoSeko sobre frases, compuertas y pares BPE (#283), de VictorUceda y Neorichi sobre rutas (#304, #321) y de FranciscoAndreo sobre lectura de memoria (#325). Esta derivación reutiliza la penalización de separadores de [Iberia Marea F](https://github.com/cervanteslabs/parametro-golfo/pull/325).

La implementación original del optimizador adapta partes de [nanochat de Andrej Karpathy](https://github.com/karpathy/nanochat/blob/92d63d4/nanochat/optim.py). Conservamos el [aviso MIT](LICENSE.nanochat) por procedencia. No hace falta ejecutar el optimizador para generar esta derivación.

Se mantienen las condiciones del [conjunto de entrenamiento](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) y del [tokenizador oficial](https://github.com/cervanteslabs/parametro-golfo/tree/main/tokenizer/spanislm-16k-baseline). No se redistribuyen filas del corpus ni documentos del examen.
