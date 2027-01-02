# Attribution and Licenses (Apache-2.0)

This package (`paola-afinidad-offline`) is built strictly for Parámetro Minigolfo (`CervantesLabs/parametro-golfo`) without retraining the neural weights, combining open-source Apache-2.0 contributions:

- **UltraGolfo-v9 (`#347`/`#348`)** — `ikergarcia1996` (Apache-2.0; includes optimizer components from `nanochat`, MIT).
- **Paola-Conjunta (`#363`/`#364`)** — `pablosanchezcontento-afk` (Apache-2.0): base weights `ck_010..ck_100` with co-trained n-gram memory (`ng_joint`).
- **Afinidad Léxica (`#371`) & special-token penalty (`#325`)** — `FranciscoAndreo` (Apache-2.0): 5 wide MoE routes (`k=6,10,14,19,26`), causal Ridge error calibration, and `soporte.safetensors` built deterministically from the first 500,000 rows of `rubenfb23/parametro-golfo-train` (`afaac338583a34e7437504a26f2bfb12f7424285`).
- **Probability blend with `ck_075` & clean wrapper pattern (`#329`, `#288`/`#289`, `#355`)** — `Greg3001`, `CalvoSeko`, `Neorichi` (Apache-2.0).
- **Offline deduplicated packaging (`tables__` + embedded `corpus` `int16`, flat shards `<=4 GB`, zero network calls, zero `mkdtemp`/`os.symlink`)** — `xoelrdgz` (Apache-2.0).
