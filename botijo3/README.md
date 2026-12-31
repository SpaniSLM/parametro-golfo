# Botijo v3 en MiniGolfo

Botijo v3 parte de **cauce-moe16-v5** (maarcoscuesta18, #108, Apache-2.0), el tercer mejor envío que cumple la regla de las 500.000 filas, y le añade cinco piezas. Todas salen de lo que tienen en común los envíos de arriba de la clasificación:

1. **24 expertos en vez de 16**, con los mismos 2 activos por token. Da más capacidad sin más cómputo por token: hay 338,9 M de parámetros totales y 67,6 M activos, sin contar las tablas que se indexan.
2. **Memoria léxica de pareja y trío con doble índice.** Son cuatro tablas de 48 componentes (131.071, 131.063, 131.059 y 131.041 filas) en lugar de una tabla hash de pares de 65.536 × 64. La pareja viene de Brétema v2.1. El trío (t-2, t-1, t) usa dos índices sobre su código exacto. Las tablas se consultan sin multiplicar.
3. **Capas Canon.** Antes de cada atención hay una convolución causal de 4 posiciones por canal, como en alberti-v3 o loop-moe16. Sus pesos empiezan en cero.
4. **Pérdida ponderada por fuente.** Entre el 60 y el 85 % del recorrido, la masa nominal de Wiki sube del 20 al 45 %, como en Brétema v7. Los datos y su orden no cambian.
5. **Caída 1 − √t** del learning rate en el último cuarto, como en cauce-lexico-raiz (#156).

Además, todo funciona en T4 con FP16, con escalado dinámico de la pérdida. Si un paso desborda, se repite el mismo lote con media escala y esas filas se cuentan en el presupuesto. El flujo residual se queda en FP32 y la activación ReLU² se acota en 256.

**Datos:** las 500.000 primeras filas, en su orden y sin repetir ninguna (12.500 pasos de 40 filas, 500 M de tokens).

**Cómputo:** 6 · N_act · D = 2,027 × 10¹⁷. Por operaciones son 2,777 × 10¹⁷, con el desglose de cauce-moe. El entrenador no deja pasar de 3 × 10¹⁷ ni con las filas repetidas.

```bash
python botijo3/test_cauce_moe.py
torchrun --standalone --nproc_per_node=2 botijo3/train.py --repo . --salida resultados/botijo-v3/s101 --micro 4
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/botijo-v3/s101 --salida resultados/botijo-v3/eval101 \
  --batch-size 8 --model-args-extra trust_remote_code=True,dtype=float32
```

**Atribución:** el modelo, el optimizador NorMuon V5 y el entrenador derivan de `cauce_moe/` de maarcoscuesta18, que a su vez parte de Cauce Léxico (EduardGilM). La pareja de doble índice y la ponderación por fuente vienen de Brétema (rubenfb23). Todo se publicó con licencia Apache-2.0.
