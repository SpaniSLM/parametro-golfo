# Decisión de arquitectura

Se eligió **Mega-Fusion NS5** antes de medir su BPB. Cada corte contiene una sola red. El modelo ejecuta el tronco una vez por ventana y combina sus probabilidades con tablas de enteros. El entrenamiento nuevo se limita a la compuerta de confianza. No hay un selector de arquitecturas.

## Por qué esta base

En la [clasificación consultada](https://github.com/cervanteslabs/parametro-golfo/blob/f4974b4b2ef3b911664051844254a29b05ab3b05/leaderboard/LEADERBOARD.md) encabezaba la lista [Baciyelmo v2](https://github.com/cervanteslabs/parametro-golfo/pull/265). Sus cinco archivos neuronales coinciden byte a byte con los de [NS5 con memoria](https://github.com/cervanteslabs/parametro-golfo/pull/255). Esto permite reutilizar las tablas y el diccionario de la misma trayectoria, sin sumar el entrenamiento de una segunda red. El [entrenamiento conjunto de red y conteos](https://github.com/cervanteslabs/parametro-golfo/pull/267) parte de otra trayectoria y aprende una compuerta distinta desde el inicio.

La hipótesis es que una secuencia reciente de aciertos o fallos de la memoria permite corregir el peso de cada orden de n-grama. El nuevo lector trabaja sobre esas señales, el token presente y la confianza del tronco. La combinación temporal y la actualización bayesiana se inspiran en [Baciyelmo v1](https://github.com/cervanteslabs/parametro-golfo/pull/253). Solo se interpola el último corte. Los [índices de frases de v2](https://github.com/cervanteslabs/parametro-golfo/pull/264) se consultan después de la corrección. La [receta](README.md) fija las constantes y las filas de cada corte.

## Qué se incorporó

| Línea | Decisión |
|---|---|
| [MoME](https://github.com/cervanteslabs/parametro-golfo/pull/189) y [MoME-Ultra v2](https://github.com/cervanteslabs/parametro-golfo/pull/227) de EduardGilM | Una ranura común y dos enrutadas entre cuatro, con ponderación sigmoide normalizada. Se aplican al lector de confianza y se conservan las claves y los valores ya aprendidos por la atención de NS5. |
| [LatentMoE y Stable LatentMoE](https://github.com/cervanteslabs/parametro-golfo/pull/182) y [LatentMoE++](https://github.com/cervanteslabs/parametro-golfo/pull/236) de EduardGilM | Se adapta la última versión de la serie revisada. Dos bancos latentes, doble RMSNorm, ganancia radial acotada y Spline-KAN7. El balanceo por idioma del lote completo y la atención sobre saltos de profundidad son propios del entrenamiento del tronco de la PR. |
| [DPCNet](https://github.com/cervanteslabs/parametro-golfo/pull/41), [v2](https://github.com/cervanteslabs/parametro-golfo/pull/79), [v3](https://github.com/cervanteslabs/parametro-golfo/pull/88) y [DPC-KAN-Pícaro](https://github.com/cervanteslabs/parametro-golfo/pull/100) de EduardGilM | DeltaProduct de rango dos y AxisWrite resumen las transiciones ya observadas. Se comprueba el cálculo por bloques contra una recurrencia paso a paso. |
| [Lexical SplineKAN v3](https://github.com/cervanteslabs/parametro-golfo/pull/89) y [Cross-SplineKAN v4](https://github.com/cervanteslabs/parametro-golfo/pull/140) de EduardGilM | Se mantiene la KAN de siete nudos de W7 y se aplica también en los expertos latentes. Introducir splines cruzadas temporales en todas las capas requeriría aprender esas conexiones del tronco. |
| [MorfMoRE v2](https://github.com/cervanteslabs/parametro-golfo/pull/125) de FranciscoAndreo | Se mantienen MorphEmbed y MoS-Morph ya presentes en W7. La referencia comparable por filas es el [envío de 500.000 filas](https://github.com/cervanteslabs/parametro-golfo/pull/158). Compartir expertos entre capas adyacentes modificaría parámetros que NS5 aprendió de forma independiente. |

## Otras propuestas revisadas

- [Tapered MoE inverso](https://github.com/cervanteslabs/parametro-golfo/pull/233) de EduardGilM reparte de 8 a 24 expertos según la profundidad. NS5 tiene 128 en cada capa. Recortar y redistribuir esos pesos alteraría el enrutamiento aprendido. Se mantienen los 128 y se activan seis.
- [H-Net](https://github.com/cervanteslabs/parametro-golfo/pull/36) y [Cauce Pares](https://github.com/cervanteslabs/parametro-golfo/pull/47) cambian el agrupamiento de las posiciones. [Cauce](https://github.com/cervanteslabs/parametro-golfo/pull/37), [Libre](https://github.com/cervanteslabs/parametro-golfo/pull/44), [Léxico](https://github.com/cervanteslabs/parametro-golfo/pull/48) y [Expertos](https://github.com/cervanteslabs/parametro-golfo/pull/52) exploran copia, puertas, memoria de pares y expertos. W7 ya cuenta con rutas de copia, memoria léxica y expertos.
- [Dory 2.0](https://github.com/cervanteslabs/parametro-golfo/pull/54), [DoryNeon](https://github.com/cervanteslabs/parametro-golfo/pull/59) y [LatentCoTGPT](https://github.com/cervanteslabs/parametro-golfo/pull/119) de EduardGilM introducen recurrencia o pasos latentes que cambiarían el coste del tronco. [Iberia-MoE](https://github.com/cervanteslabs/parametro-golfo/pull/206) de FranciscoAndreo usa otro reparto de expertos y tres pasadas de entrenamiento. La receta elegida conserva la trayectoria NS5 y su contabilidad.

Los resultados de las PR proceden de modelos y recetas distintas. Una única ejecución con semilla 101 mide el conjunto de la fusión. No permite atribuir su diferencia de BPB a cada componente por separado.
