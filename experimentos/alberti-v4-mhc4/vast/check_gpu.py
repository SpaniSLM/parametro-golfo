"""Puerta antes de gastar: el camino rápido de entrenamiento (F.grouped_mm BF16 + autocast) debe dar la
misma pérdida que el camino FP32 por experto en esta GPU, con y sin mHC. Código de salida 0 solo si pasa."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_alberti_v4_mhc4 import _objective, _tiny, _wake_up  # noqa: E402


def main() -> int:
    assert torch.cuda.is_available(), "sin GPU CUDA"
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} torch {torch.__version__} cuda {torch.version.cuda}")
    ok = True
    for n in (1, 4):
        net = _tiny(n).cuda().train()
        _wake_up(net)
        ids = torch.randint(2, 256, (2, 32), device="cuda")
        y = torch.randint(2, 256, (2, 32), device="cuda")
        rw = torch.tensor([0.8, 1.2], device="cuda")
        with torch.no_grad():
            ref = net.objective(ids, y, row_weights=rw, use_grouped_mm=False)[0].float()
            with torch.autocast("cuda", torch.bfloat16):
                fast = net.objective(ids, y, row_weights=rw, use_grouped_mm=True)[0].float()
        rel = abs(fast.item() - ref.item()) / abs(ref.item())
        good = rel < 2e-2
        ok &= good
        print(f"mhc_streams={n}: loss fp32={ref.item():.5f} grouped_mm/bf16={fast.item():.5f} rel={rel:.2e} {'OK' if good else 'FALLA'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
