#!/usr/bin/env python3
"""Comprobaciones de R9 en GPU, con modelos pequeños y en float32.

  python golfo/r8/comprobar_r9.py

Para cada configuración (densa, MoE y todo junto):
- causalidad: cambiar el token p no altera ninguna salida en posiciones < p;
- documentos: cambiar tokens de un documento no altera las salidas de los documentos siguientes;
- las probabilidades de la mezcla suman 1;
- la pérdida de entrenamiento (flex_attention + BlockMask) y las log-probabilidades de transformers coinciden;
- el MoE con grouped_mm (GPU) da lo mismo que el bucle por experto (CPU), y los gradientes también;
- la memoria léxica (también las tablas de afijos) no mira antes del <eos> que abre el documento;
- la configuración del envío r8 (puertas con señales, SSMax, n-grama aprendido y rama extra, 8 tablas, lex_dropout);
- la configuración del envío r9 (lo anterior + Memory Mosaics: la última cabeza KV usa la clave del token anterior).
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from modeling_r8 import MoE, R8Config, R8LM, doc_ids  # noqa: E402

EOS = 1
NOISE = 1e-5
SMALL = dict(vocab_size=512, hidden_size=128, num_hidden_layers=4, head_dim=32, attn_dim=128, num_key_value_heads=2,
             intermediate_size=256, moe_experts=0, pointer=16, max_position_embeddings=256, lex_dim=16, ple=8)
LEX = dict(lex_sizes=[4093, 4091, 4079, 4073, 4057, 4051])
LEX8 = dict(lex_sizes=[4093, 4091, 4079, 4073, 4057, 4051, 4049, 4027])
CONFIGS = {
    "densa": dict(),
    "moe": dict(moe_experts=8, moe_topk=2, moe_hidden=64, moe_shared=64),
    "moe_lex": dict(moe_experts=8, moe_topk=2, moe_hidden=64, moe_shared=64, **LEX),
    "todo": dict(moe_experts=8, moe_topk=2, moe_hidden=64, moe_shared=64, value_embeds=2, backout=True,
                 softcap=23.0, copy_null=True, copy_heads=2, **LEX),
    "todo_relu_sin_canon": dict(moe_experts=8, moe_topk=3, moe_hidden=64, moe_shared=0, value_embeds=1,
                                act="relu2", canon=False, **LEX),
    "r8_envio": dict(moe_experts=8, moe_topk=2, moe_hidden=64, moe_shared=64, value_embeds=2, backout=True,
                     gate_feats=True, ssmax=True, ngram_learn=True, ngram_extra=(3,), lex_dropout=0.1, **LEX8),
    "r9_envio": dict(moe_experts=8, moe_topk=2, moe_hidden=64, moe_shared=64, value_embeds=2, backout=True,
                     gate_feats=True, ssmax=True, ngram_learn=True, ngram_extra=(3,), lex_dropout=0.1, mosaic=True, **LEX8),
}


def random_ids(b, t, gen):
    ids = torch.randint(2, 40, (b, t), generator=gen)
    for r in range(b):
        for p in torch.randint(1, t, (4,), generator=gen).tolist():
            ids[r, p] = EOS
    return ids


def build(extra):
    torch.manual_seed(0)
    net = R8LM(R8Config(**{**SMALL, **extra})).cuda().eval()
    tab = torch.arange(SMALL["vocab_size"], dtype=torch.float32)
    tab[2:] = (tab[2:] - 2) % 17 + 2
    net.canon_table.copy_(tab)
    if hasattr(net, "affix_table"):  # sufijo, prefijo y comienzo de palabra inventados para las pruebas
        g = torch.Generator().manual_seed(3)
        aff = torch.stack([torch.randint(0, 50, (SMALL["vocab_size"],), generator=g),
                           torch.randint(0, 50, (SMALL["vocab_size"],), generator=g),
                           torch.randint(0, 2, (SMALL["vocab_size"],), generator=g)], -1).float()
        net.affix_table.copy_(aff)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if any(k in n for k in ("gate", "router", "lag", "unet", "calib", "mix", "conv_", "vres", "backout",
                                    "ve_gain", "ssmax", "ngram_x", "mosaic")):
                p.add_(torch.randn_like(p) * 0.3)
        for n, b in net.named_buffers():
            if n.endswith("router_bias"):
                b.copy_(torch.randn_like(b) * 0.1)
    return net


@torch.no_grad()
def check_config(name, extra, gen):
    from torch.nn.attention.flex_attention import create_block_mask
    net = build(extra)
    b, t = 3, 200
    ids = random_ids(b, t, gen).cuda()
    lp = net(ids).logits
    sum_err = lp.logsumexp(-1).abs().max().item()
    assert sum_err < 1e-4, sum_err
    x, y = ids[:, :-1], ids[:, 1:]
    docx = doc_ids(x, EOS)
    bmx = create_block_mask(lambda bb, h, q, kv: (q >= kv) & (docx[bb, q] == docx[bb, kv]), b, None, t - 1, t - 1,
                            device="cuda")
    nll, zl, aux, load = net.objective(x, y, bmx)
    ref = -net(x).logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    diff = (nll - ref).abs().max().item()
    assert diff < 1e-4, diff
    if extra.get("moe_experts"):
        assert aux is not None and torch.isfinite(aux) and load.shape == (SMALL["num_hidden_layers"], extra["moe_experts"])
        assert torch.allclose(load.sum(-1), torch.full_like(load[:, 0], x.numel() * extra["moe_topk"]))
    worst = 0.0
    for p in (5, 77, 150, 199):
        ids2 = ids.clone()
        ids2[:, p] = (ids2[:, p] + 7) % SMALL["vocab_size"]
        ids2[:, p] = torch.where(ids2[:, p] == EOS, 3, ids2[:, p])
        ids2[:, p] = torch.where(ids[:, p] == EOS, EOS, ids2[:, p])
        worst = max(worst, (net(ids2).logits[:, :p] - lp[:, :p]).abs().max().item())
    assert worst < NOISE, f"{name}: fuga de futuro {worst}"
    leak = 0.0
    for r in range(b):
        last = int((ids[r] == EOS).nonzero().max())
        if last < 2:
            continue
        ids3 = ids.clone()
        before = ids3[r, :last]
        ids3[r, :last] = torch.where(before == EOS, EOS, (before * 13 + 5) % 38 + 2)
        leak = max(leak, (net(ids3).logits[r, last:] - lp[r, last:]).abs().max().item())
    assert leak < NOISE, f"{name}: fuga entre documentos {leak}"
    print(f"{name:20s} suma 1 ±{sum_err:.1e} · entrenamiento vs HF {diff:.1e} · futuro {worst:.0e} · "
          f"documento anterior {leak:.1e}")


def check_moe_paths():
    """grouped_mm (GPU) frente al bucle por experto (CPU): salida y gradientes."""
    torch.manual_seed(0)
    c = R8Config(**{**SMALL, "moe_experts": 8, "moe_topk": 2, "moe_hidden": 64, "moe_shared": 64})
    m = MoE(c)
    torch.nn.init.normal_(m.w_up, std=0.1)
    torch.nn.init.normal_(m.w_down, std=0.1)
    z = torch.randn(2, 50, c.hidden_size)
    outs = []
    for dev in ("cpu", "cuda"):
        mm = MoE(c).to(dev)
        mm.load_state_dict(m.state_dict())
        zz = z.detach().clone().to(dev).requires_grad_(True)
        y, aux, load = mm(zz)
        (y.square().sum() + aux).backward()
        outs.append((y.detach().cpu(), zz.grad.cpu(), mm.w_up.grad.cpu(), mm.w_down.grad.cpu(), load.cpu()))
    errs = [(a - b).abs().max().item() for a, b in zip(*outs)]
    assert max(errs) < 1e-3 * max(1.0, outs[0][2].abs().max().item()), errs
    print(f"MoE grouped_mm = bucle por experto (salida, gradientes y carga; máx. {max(errs):.1e})")


def check_lexical_doc():
    """La memoria léxica de una posición solo depende de su documento (y de nada anterior al <eos>)."""
    net = build(dict(LEX8))
    ids = torch.tensor([[5, 6, 7, 8, EOS, 9, 10, 11, 12]], device="cuda")
    ids2 = ids.clone()
    ids2[0, :4] = torch.tensor([20, 21, 22, 23])
    with torch.no_grad():
        a, b = net.lexical(ids), net.lexical(ids2)
    assert torch.equal(a[0, 4:], b[0, 4:]) and not torch.equal(a[0, :4], b[0, :4])
    print("memoria léxica (8 tablas, con afijos): no cruza el <eos>")


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gen = torch.Generator().manual_seed(1)
    check_moe_paths()
    check_lexical_doc()
    for name, extra in CONFIGS.items():
        check_config(name, extra, gen)
    print("COMPROBACIONES: ok")


if __name__ == "__main__":
    main()
