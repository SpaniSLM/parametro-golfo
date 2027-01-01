"""Puerta antes de gastar, en esta GPU:
1. Fase 1 (float): el camino rápido de entrenamiento (F.grouped_mm BF16 + autocast) da la misma pérdida que
   el camino FP32 por experto. Si falla, código de salida 1: no lances el run.
2. Fase 2 (QAT ternario, pendiente): lo mismo con el cuantizador en lam = 1, y `torch.compile` de
   `net.objective` no recompila cuando lam pasa de 0 a 1 (los offsets son buffers que se rellenan en el
   sitio) y el grafo compilado ve los offsets nuevos. Si solo falla esto, avisa (AVISO_FASE2) y sale con 0,
   porque no afecta al run float."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_unamuno_v3 import _tiny, _wake_up  # noqa: E402
from tq2_qat import tq2_refresh  # noqa: E402

CASOS = (("float", False, None), ("tq2 lam=1", True, 1.0))  # misma forma diminuta alineada a 256


def _red(tq2, lam):
    net = _tiny(1, tq2=tq2).cuda().train()
    _wake_up(net)
    if lam is not None:
        tq2_refresh(net, lam)
    return net


def _compile_sin_recompilar(ids, y, rw) -> bool:
    # torch.compile: lam 0 -> 1 sin recompilar, y el grafo compilado usa los offsets nuevos
    net = _red(True, 0.0)
    fn = torch.compile(net.objective, dynamic=False)

    def perdida(f):
        torch.manual_seed(0)
        with torch.autocast("cuda", torch.bfloat16):
            loss = f(ids, y, row_weights=rw, use_grouped_mm=True)[0]
        loss.backward()
        net.zero_grad(set_to_none=True)
        return loss.item()

    l0 = perdida(fn)
    tq2_refresh(net, 1.0)
    torch._dynamo.config.error_on_recompile = True
    try:
        l1 = perdida(fn)
        recompila = False
    except Exception as e:  # noqa: BLE001
        print(f"torch.compile recompila al cambiar lam: {type(e).__name__}: {str(e)[:300]}")
        l1, recompila = float("nan"), True
    torch._dynamo.config.error_on_recompile = False
    l1_ref = perdida(net.objective)
    good = (not recompila) and abs(l1 - l1_ref) / abs(l1_ref) < 2e-2 and abs(l1 - l0) > 1e-4
    print(f"compile: lam=0 {l0:.5f} lam=1 {l1:.5f} (sin compilar {l1_ref:.5f}) {'OK' if good else 'FALLA'}")
    return good


def main() -> int:
    assert torch.cuda.is_available(), "sin GPU CUDA"
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} torch {torch.__version__} cuda {torch.version.cuda}")
    ids = torch.randint(2, 256, (2, 32), device="cuda")
    y = torch.randint(2, 256, (2, 32), device="cuda")
    rw = torch.tensor([0.8, 1.2], device="cuda")
    ok = {False: True, True: True}  # por fase: False = float (fase 1), True = cuantizador (fase 2)
    for nombre, tq2, lam in CASOS:
        try:
            net = _red(tq2, lam)
            with torch.no_grad():
                ref = net.objective(ids, y, row_weights=rw, use_grouped_mm=False)[0].float()
                with torch.autocast("cuda", torch.bfloat16):
                    fast = net.objective(ids, y, row_weights=rw, use_grouped_mm=True)[0].float()
            rel = abs(fast.item() - ref.item()) / abs(ref.item())
            good = rel < 2e-2
            print(f"{nombre}: loss fp32={ref.item():.5f} grouped_mm/bf16={fast.item():.5f} rel={rel:.2e} {'OK' if good else 'FALLA'}")
        except Exception as e:  # noqa: BLE001
            good = False
            print(f"{nombre}: {type(e).__name__}: {str(e)[:300]}")
        ok[tq2] &= good

    try:
        ok[True] &= _compile_sin_recompilar(ids, y, rw)
    except Exception as e:  # noqa: BLE001
        ok[True] = False
        print(f"compile: {type(e).__name__}: {str(e)[:300]}")
    if not ok[True]:
        print("AVISO_FASE2: el camino del cuantizador falla en esta GPU (no afecta al run float)")
    return 0 if ok[False] else 1


if __name__ == "__main__":
    sys.exit(main())
