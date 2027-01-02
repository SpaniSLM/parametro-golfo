# Ablación de SplineKAN v1 en Minigolfo

Dos controles de la implementación congelada en 4a6439f. Semilla 101, 12 bloques de ancho 704 y 11 cabezas de 64. Se mantienen RMSNorm, QK-Norm, RoPE, ganancias iniciales de 1,5, tabla compartida, salidas de atención y FFN a cero, recorte, Muon con cinco iteraciones y AdamW, tasas y calendario de v1. Se usa el primer parquet en orden, con la revisión y SHA-256 comprobados en get_data.py y train.py. Cada lote tiene 64 filas y predice 64.000 tokens. Se evalúan los cinco cortes una vez terminado cada entrenamiento.

- **relu2** conserva los pesos iniciales comunes bit a bit. Se elimina el grupo de coeficientes de AdamW. El cuadrado de ReLU se calcula en FP32 y se devuelve en el tipo de la proyección. Equivale a fijar los coeficientes de cada canal en (0, 1, 0).
- **swiglu** calcula SiLU(gate) × up en FP32 y convierte el producto al tipo de up antes de down. Muon agrupa las tres matrices por separado. El ancho ideal es 1877⅓. Con 1856 hay 3.919.872 pesos por FFN, un 1,14 % menos que los 3.964.928 de v1. Con 1920 habría 4.055.040. La matriz adicional cambia la secuencia de inicialización aleatoria.

## Cómputo

Se aplica la contabilidad de kan_minigolfo/audit.py, con atención cuadrada completa, tres veces el coste de la pasada hacia delante, todos los productos y operaciones escalares de Muon, AdamW, recorte y margen por paso. Por componente se cuentan cuatro operaciones para ReLU² (máximo, producto y dos de margen), doce para SwiGLU (negación, exponencial, suma, división, dos productos y margen). Cada corte agota los lotes completos que caben en esa fracción de 3 × 10¹⁷ FLOPs. Los costes específicos y cortes exactos se generan con audit.py.

Con este criterio los modelos ven prefijos de distinta longitud. La comparación con ReLU² mide el efecto de permitir el aprendizaje de las curvas con presupuesto fijo. SwiGLU también cambia la topología y el ancho. Una sola semilla no permite evaluar variabilidad entre repeticiones. La referencia GPT usa 6ND y cortes por tokens. Su diferencia conjunta con ReLU² incluye arquitectura, optimizador, calendario y exposición a datos.

## Reproducción desde la raíz

Usar las versiones de requirements.txt para las pruebas y la verificación. El cliente de HF Jobs requiere un entorno separado con huggingface_hub 2.8.0 y httpx. El lanzamiento factura una H200 durante un máximo de 7200 segundos. La carpeta de resultados debe estar libre de ejecuciones anteriores.

```sh
export PYTHONDONTWRITEBYTECODE=1
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python -m unittest kan_ablation.test_kan -v
python -m kan_ablation.audit
PYTHONPATH=resultados/kan_minigolfo/hub python kan_ablation/client.py launch
python -m kan_ablation.verify
python -m kan_ablation.report
```

El cliente comprueba los SHA-256 antes de confirmar la transferencia. Si se desconecta, usar collect en lugar de launch. La clave efímera en resultados/kan_ablation/.private es solo para la transferencia y debe excluirse de las copias. Los modelos quedan en resultados/kan_ablation/{relu2,swiglu}/s101/ck_* y los resultados de lm_eval en eval_bpb junto a s101. El verificador local carga cada modelo, valida los 600 documentos con el agregador oficial y compara los JSON originales de leaderboard/referencia/baseline y resultados/kan_minigolfo. Las diferencias se calculan antes de redondear. Un valor negativo de KAN menos control favorece a KAN.
