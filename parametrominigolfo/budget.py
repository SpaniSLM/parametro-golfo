"""Plan determinista de MiniGolfo. Comprobar el coste ANTES de ejecutar cada lote."""

import random
from collections import Counter
from dataclasses import dataclass

BUDGET = 300_000_000_000_000_000
ROWS = 500_000
BATCH = 128
MILESTONES = (10, 25, 50, 75, 100)
NS_STEPS = 5


def muon_parameter(name, p):
    return p.ndim == 2 and ".op." in name and ".router." not in name


def muon_cost(net):
    # Dos productos rectangulares y uno cuadrado por iteración de Newton-Schulz.
    cost = 0
    for name, p in net.named_parameters():
        if muon_parameter(name, p):
            a, b = sorted(p.shape)
            cost += NS_STEPS * (4 * a * a * b + 2 * a**3)
    return cost


def cost(cfg, loops, conditioned):
    """FLOPs estimados de forward y backward, separando el coste por microlote."""
    a, b = cfg.n_input_layers, cfg.n_input_layers + cfg.n_recurrent_layers
    layers = cfg.layer_types
    counts = Counter(layers[:a] + layers[a:b] * loops + layers[b:])
    d, t = cfg.hidden_size, cfg.max_position_embeddings
    h, m = cfg.linear_num_value_heads, cfg.linear_num_householder
    v = h * cfg.linear_value_head_dim
    key = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    q, kv = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
    matrices = {
        "linear_attention": d * ((m + 1) * (v + key + h) + v)
        + (m * v + (m + 1) * key) * cfg.linear_conv_kernel_dim,
        "local": d * (2 * q + 2 * kv),
        "global": d * (2 * q + kv),
        "mlp": 2 * d * cfg.intermediate_size,
        "moe": d * (cfg.experts + 3 * (cfg.shared_dim + cfg.top_k_experts * cfg.expert_dim)),
    }
    # El embedding es una consulta. La proyección al vocabulario se ejecuta una vez.
    active = cfg.vocab_size * d + loops * d * d + sum(matrices[n] * f for n, f in counts.items())
    cond_cost = 0
    if conditioned:
        c, r = cfg.loop_conditioning_hidden_size, cfg.loop_adapter_rank
        adapted = loops * cfg.n_recurrent_layers + cfg.n_output_layers
        active += adapted * 2 * d * r
        cond_cost = 6 * (
            loops * (3 * c * c + c * d)
            + adapted * c * (3 * d + r)
            + (loops - 1) * (2 + int(cfg.loop_input_mixing)) * c * d
        )
    gdp = 3 * counts["linear_attention"] * (4 * m + 2) * v * cfg.linear_key_head_dim
    # Global: T(T+1)/2 pares. SDPA con máscara local puede calcular la matriz completa.
    attention = 6 * q * ((t + 1) * counts["global"] + 2 * t * counts["local"])
    mixing = 3 * d * (4 * 3 + 2 * cfg.top_k_experts * counts["moe"])
    return {
        "active": active,
        "flops_6nd": 6 * active,
        "gdp": gdp,
        "attention": attention,
        "mixing": mixing,
        "per_token": 6 * active + gdp + attention + mixing,
        "per_microbatch": cond_cost,
    }


@dataclass(frozen=True)
class Step:
    chunks: tuple[tuple[int, int], ...]  # (filas, vueltas)
    mixed: bool
    flops: int
    flops_6nd: int
    checkpoint: int | None


def plan(
    cfg, optimizer_flops, seed=101, microbatch=32, microbatch_loop=28, switch=0.60, budget=BUDGET, rows=ROWS
):
    if not 0 <= switch <= 1 or min(microbatch, microbatch_loop, budget, rows) <= 0:
        raise ValueError("Configuración de entrenamiento inválida")
    rng = random.Random(seed + 1000)
    total = base = 0
    result = []
    cuts = iter(MILESTONES[:-1])
    target = next(cuts)
    table = {
        (k, mixed): cost(cfg, k, mixed)
        for mixed in (False, True)
        for k in range(1, cfg.n_recurrent_loops + 1)
    }
    for _ in range(min(rows, ROWS) // BATCH):
        mixed = total >= switch * budget
        k = rng.randint(1, cfg.n_recurrent_loops) if mixed else 1
        groups = (
            [(BATCH, 1, microbatch)]
            if k == 1
            else [(BATCH // 8, 1, microbatch), (7 * BATCH // 8, k, microbatch_loop)]
        )
        chunks = tuple((min(mb, n - i), depth) for n, depth, mb in groups for i in range(0, n, mb))
        extra, extra6 = optimizer_flops, 0
        for n, depth in chunks:
            row = table[depth, mixed]
            tokens = cfg.max_position_embeddings * n
            extra += row["per_token"] * tokens + row["per_microbatch"]
            extra6 += row["flops_6nd"] * tokens
        if total + extra > budget:
            break
        total += extra
        base += extra6
        cut = None
        if target and 100 * total >= target * budget:
            cut = target
            target = next(cuts, None)
        result.append(Step(chunks, mixed, total, base, cut))
    if not result or target or result[-1].checkpoint or result[-1].flops < 0.99 * budget:
        raise ValueError("El plan no completa los cinco cortes dentro del presupuesto")
    last = result[-1]
    result[-1] = Step(last.chunks, last.mixed, last.flops, last.flops_6nd, 100)
    return result
