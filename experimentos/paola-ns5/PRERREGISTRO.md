# Prerregistro: paola-ns5 (2-ene-2027, 09:20 UTC)

Escrito con el entreno recién lanzado (instancia 69561414, arranque a las 09:10 UTC), antes de tener ningún corte, ninguna pérdida y ningún examen. No se cambia después.

## Hipótesis

La #363/#364 (paola-conjunta, pablosanchezcontento-afk, 0,925732) ortogonaliza los expertos con los 3 primeros coeficientes de un Polar Express pensado para 5 pasos (optim.py:158 y :566). Con 3 pasos, los valores singulares de [0,01; 1] acaban entre 0,2 y 1,85 de forma errática. Con los 5 pasos quedan entre 0,86 y 1,13.

Completar los 5 pasos, al mismo cómputo, baja el BPB ponderado de ck_100.

Previsión de los workflows w7s690qpy y w7agkgwto: Δ ≈ −0,5 mBPB, con un intervalo del 80 % de [+1; −2], y P(< 0,925732) ≈ 45–55 %.

## Un solo cambio

- `expert_optimizer: muon_gram_ns5`: los 5 pasos de Polar Express en espacio de Gram y en FP64, porque train.py deja activado TF32 y la iteración de Gram con 5 pasos en TF32 se desestabiliza (crítica de w7s690qpy).
- `flops_audit.py` cobra los pasos que se ejecutan (5) en lugar de un 3 fijo. Es una corrección del coste cobrado, no un cambio de reglas.

Se mantiene todo lo demás de la #363:

- semilla 101;
- los mismos datos en el mismo orden;
- `flop_target` 2,9713e17. El plan recorta pasos (~12.074 en lugar de 12.247) para pagar los +3,48e11 FLOPs por paso;
- la compuerta conjunta;
- el ajuste posterior (`--ng-joint`, 0,2 con ck_075, rutas6);
- los paquetes;
- la receta final de ck_100: mezcla 0,05 con ck_075 y −ln 256 en <bos>/<eos>, con los módulos de la #355 sin cambios;
- la orden del examen (examinar.sh).

FLOPs: entreno ≤ 2,9713e17, más el ajuste (≈1,41e15), queda ≤ 2,995e17 (LIMIT de pg_posthoc/audit.py) < 3e17.

## Exámenes

- Un examen oficial por paquete y una sola vez: ck_010, ck_025, ck_050 y ck_075 (paquetes publico/), y ck_100 (receta final).
- El control (el paquete ck_100 sin mezcla ni penalización) es solo un diagnóstico para comparar con el 0,926151 de la #364. No sirve para elegir nada.
- No hay más configuraciones, semillas ni repeticiones que elegir. No se mira el examen para decidir nada del envío.

## Publicación

- **El envío completo se publica sea cual sea el resultado**, con Base #364 y los créditos completos. Si sale peor, también se publica: los resultados negativos se publican.
- Código en `experimentos/paola-ns5/` y pesos de los 5 cortes en Hugging Face. Se abre como borrador y se marca lista cuando la ficha diga «Completo».

## Paradas (solo por fallos técnicos, nunca por el examen)

- Pérdida NaN o infinita, o un fallo del trabajo que no se arregle reanudando.
- Pérdida de entreno que sube más de 0,5 nats sobre su mínimo a partir del paso 1.000 (divergencia).
- Gasto real de este intento por encima de 16 USD.

En cualquiera de esos casos se destruye la instancia y se publica lo ocurrido como resultado negativo.

## Créditos que irán en la PR

- ikergarcia1996: UltraGolfo v9, #347/#348, y la elección de Gram-NS3.
- pablosanchezcontento-afk: compuerta conjunta, #267 y #363/#364; código base Apache-2.0 con su NOTICE.
- FranciscoAndreo: −ln 256, #325.
- Greg3001: mezcla con ck_075, #329.
- CalvoSeko: idea de la mezcla, #288/#289, y #283.
- Iznardo: #193.
- Polar Express: Amsel et al., arXiv:2505.16932.
- Nuestras PRs #251 (N5) y #355 (módulos).

## Nota añadida a las 09:24 UTC (sin resultados todavía)

La instancia 69561414 se desalojó antes de empezar el entreno (solo llegó a la prueba de GPU) y se destruyó. El mismo trabajo, sin ningún cambio de diseño, corre en 69563203 (H200 NVL, Illinois). La prueba de GPU tenía un error en un espectro de prueba (dtype) y se corrigió; la parte ya medida dio un error de 1,6e-12 con 5 pasos en FP64.

## Plan calculado en la instancia (09:26 UTC, antes de entrenar)

- 12.074 pasos y 772.736 filas, de ellas 272.736 repetidas.
- FLOPs de entreno: 297.124.349.029.495.758, por debajo del objetivo de 2,9713e17.
- Newton-Schulz: 1,3486e12 FLOPs por paso (con ns3 eran 1,0007e12).
- Cortes en los pasos 1.207, 3.018, 6.037, 9.056 y 12.074.
- Prueba de GPU (69563203, H200 NVL): con 5 pasos en FP64, error ≤ 2,5e-12 y σmax ≤ 1,141 en los 10 casos; con 3 pasos en TF32 (la #363), error entre 2,4e-3 y 2,4e-2 y σmax de hasta 1,87.
- Coste: 31,4 ms por llamada a tamaño real, frente a 9,3 ms con ns3.
- El entreno empezó desde cero a las 09:26:18 UTC.
