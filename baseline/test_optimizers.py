"""Pruebas sin corpus, GPU ni descargas. Ejecutar python -m pytest baseline."""
import copy
import math

import pyarrow as pa
import pytest
import torch

import train_optimizers as train
from model import GPT
from optimizers import build_optimizers, normalize_rows, orthogonalize


@pytest.mark.parametrize("model,stage,params,steps", [
    ("baseline", "minigolfo", 97_638_912, 3906),
    ("baseline", "golfo", 97_638_912, 15625),
    ("1b", "minigolfo", 990_365_696, 394),
    ("1b", "golfo", 990_365_696, 1577),
])
def test_budget(model, stage, params, steps):
    args = train.parse_args(["--modelo", model, "--etapa", stage])
    plan = train.training_plan(args)
    assert (plan["parametros"], plan["pasos"]) == (params, steps)
    assert plan["flops_6nd"] == 6 * params * plan["tokens"] <= train.STAGES[stage]["flops"]
    assert plan["tokens"] == steps * 128_000 <= train.STAGES[stage]["tokens"]
    assert list(plan["checkpoints"].values()) == [round(steps * f) for f in (0.10, 0.25, 0.50, 0.75, 1.0)]
    args.pasos = steps + 1
    with pytest.raises(ValueError):
        train.training_plan(args)


def test_ordered_prefix(monkeypatch):
    calls = []

    def download(dataset, path, **kwargs):
        assert dataset == train.DATASET and kwargs["revision"] == train.REVISION
        calls.append(path)
        return len(calls)

    def read_table(index, columns):
        return pa.table({"tokens": [[n] * 1001 for n in (2 * index - 1, 2 * index)]})

    monkeypatch.setattr(train, "hf_hub_download", download)
    monkeypatch.setattr(train.pq, "read_table", read_table)
    rows = train.load_rows(3)
    assert rows.shape == (3, 1001)
    assert rows[:, 0].tolist() == [1, 2, 3]
    assert calls == [f"data/train-{i:05d}-of-00004.parquet" for i in range(2)]


def tiny():
    return GPT(32, layers=1, width=8, heads=2, mlp=32, context=8)


def update(net, opts, seed=7):
    torch.manual_seed(seed)
    for p in net.parameters():
        p.grad = torch.randn_like(p)
    for opt in opts.values():
        opt.step()


@pytest.mark.parametrize("mode", ["adamw", "muon", "normuon"])
def test_partition_and_resume(mode, tmp_path):
    plan = train.training_plan(train.parse_args(["--optimizador", mode]))
    net = tiny()
    opts = build_optimizers(net, **plan["optim"])
    assigned = [p for opt in opts.values() for g in opt.param_groups for p in g["params"]]
    assert len(assigned) == len(set(assigned)) == len(list(net.parameters()))
    assert set(assigned) == set(net.parameters())
    decay, rest = opts["adamw"].param_groups
    assert decay["weight_decay"] == 0.1 and rest["weight_decay"] == 0
    assert set(rest["params"]) == {p for p in net.parameters() if p.ndim == 1}
    if mode == "adamw":
        assert set(decay["params"]) == {p for p in net.parameters() if p.ndim == 2}
    else:
        assert set(decay["params"]) == {net.emb.weight}
        assert set(opts["matrix"].param_groups[0]["params"]) == {p for p in net.blocks.parameters() if p.ndim == 2}
    update(net, opts)
    state = {"plan": plan, "model": net.state_dict(), "optimizers": {k: v.state_dict() for k, v in opts.items()}}
    torch.save(state, tmp_path / "resume.pt")
    other = tiny()
    resumed = build_optimizers(other, **plan["optim"])
    saved = torch.load(tmp_path / "resume.pt", weights_only=True)
    with pytest.raises(ValueError):
        train.restore(saved, {**plan, "semilla": 0}, other, resumed)
    train.restore(saved, plan, other, resumed)
    update(net, opts, seed=8)
    update(other, resumed, seed=8)
    for a, b in zip(net.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_original_adamw_resume():
    plan = train.training_plan(train.parse_args([]))
    net, other = tiny(), tiny()
    original = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.dim() >= 2], "weight_decay": 0.1},
                                 {"params": [p for p in net.parameters() if p.dim() < 2], "weight_decay": 0.0}],
                                lr=6e-4, betas=(0.9, 0.95), fused=False)
    update(net, {"adamw": original})
    opts = build_optimizers(other, **plan["optim"])
    state = {"model": net.state_dict(), "opt": copy.deepcopy(original.state_dict()), "total": 3906}
    train.restore(state, plan, other, opts)
    update(other, opts, seed=8)
    update(net, {"adamw": original}, seed=8)
    for a, b in zip(net.parameters(), other.parameters()):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("mode", ["muon", "normuon"])
def test_matrix_update(mode):
    plan = train.training_plan(train.parse_args(["--optimizador", mode, "--lr-matriz", "0.001"]))
    net = tiny()
    opts = build_optimizers(net, **plan["optim"])
    p = net.blocks[0].up.weight
    before = p.detach().clone()
    update(net, opts)
    direction = orthogonalize(p.grad * (0.05 + 0.95 * 0.05), 5)
    if mode == "normuon":
        variance = opts["matrix"].state[p]["variance"]
        torch.testing.assert_close(variance, 0.05 * direction.square().mean(1, keepdim=True))
        unit = torch.nn.functional.normalize(direction, dim=1)
        direction = unit * (direction.norm() / unit.norm())
    expected = before * (1 - 0.001 * 0.1) - 0.001 * 0.2 * math.sqrt(32) * direction
    torch.testing.assert_close(p, expected, atol=1e-7, rtol=1e-5)
    zero = orthogonalize(torch.zeros(8, 32), 5)
    normalize_rows(zero, torch.zeros(8, 1), 0.95)
    assert zero.count_nonzero() == 0


@pytest.mark.parametrize("shape", [(12, 4), (4, 12)])
def test_newton_schulz(shape):
    grad = torch.randn(shape, dtype=torch.float64)
    x = grad / grad.norm()
    for _ in range(5):
        gram = x @ x.T
        x = 3.4445 * x - 4.775 * gram @ x + 2.0315 * gram @ gram @ x
    torch.testing.assert_close(orthogonalize(grad, 5), x)


def test_hf_export(tmp_path):
    model = dict(layers=1, width=16, heads=2, mlp=64)
    net = GPT(train.VOCAB, **model).eval()
    train.save_hf(net, tmp_path, model)
    exported = train.GPTNeoXForCausalLM.from_pretrained(tmp_path).eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(exported(tokens).logits, net(tokens), atol=1e-6, rtol=1e-5)
    assert (tmp_path / "tokenizer.json").exists()
