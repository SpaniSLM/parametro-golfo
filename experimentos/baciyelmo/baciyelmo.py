"""Baciyelmo · reconstrucción de los cinco cortes y evaluación de Minigolfo.

Ejecutar con python experimentos/baciyelmo/baciyelmo.py test o evaluar.
Solo lee fuentes públicas y escribe artefactos en resultados/baciyelmo.
"""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from modeling_mambrino import (
    NG_REPO,
    NG_REV,
    ODDS,
    PRIOR,
    Gen27W7Config,
    Gen27W7ForCausalLM,
    MambrinoForCausalLM,
    context_key,
    ng_gate,
    sparse_gather,
)
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_SHA = "8b5aef0a9a972a0c8201815fb10de631add66d84692c03f8e0e96fd27eeb9669"
OFFICIAL = "0a1a2a83f438ece7d37dc1e9dd0f99041cbb2b62"
OFFICIAL_REPO = "https://github.com/cervanteslabs/parametro-golfo.git"
TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
ROOT = Path("resultados/baciyelmo").resolve()
HF = ROOT / "hf"
RESULTS = ROOT / "evaluacion"
PACKAGE = ROOT / "examen_baciyelmo_101.json"
CUTS = {
    "10": [
        3221439124,
        "86d9dbd7d77d06201749d71272575b726eab7da613073fb75dabf817f4147cde",
        {
            "3": [3339001, 5789683],
            "4": [2946810, 3744231],
            "5": [2131665, 2378977],
            "6": [1592159, 1685924],
            "7": [1280014, 1328058],
        },
        [76230, 76480],
    ],
    "25": [
        4037068760,
        "c6edc111ea069598d549a44a2f96304bd1ddeb905c20c96621c528115a2c9f47",
        {
            "3": [9060369, 18195812],
            "4": [9437880, 13048710],
            "5": [7292276, 8528740],
            "6": [5503998, 5961341],
            "7": [4402236, 4618577],
        },
        [190932, 191232],
    ],
    "50": [
        5351535816,
        "e36e8587678ee0f19481fe17965f2219735d2c1656d46434994a5b7e7e9037a7",
        {
            "3": [16672421, 36722919],
            "4": [19470296, 28437237],
            "5": [15944286, 19260784],
            "6": [12302119, 13549652],
            "7": [9897449, 10468410],
        },
        [382164, 382464],
    ],
    "75": [
        6260675204,
        "78f0abe5ee5052b23606f94c8ce4c3a764a538b6619e0f2ad274c7cfe6ce99f1",
        {
            "3": [21384042, 48898843],
            "4": [26211741, 39156945],
            "5": [22045557, 26992476],
            "6": [17210096, 19096047],
            "7": [13905424, 14762588],
        },
        [499600, 500000],
    ],
    "100": [
        6260675204,
        "3b44942922ceda4b0c1d9be41ff6be27d551418f577a67ae07f233d38cba5adc",
        {
            "3": [21384042, 48898843],
            "4": [26211741, 39156945],
            "5": [22045557, 26992476],
            "6": [17210096, 19096047],
            "7": [13905424, 14762588],
        },
        [499200, 500000],
    ],
}
BASE_HASHES = {
    "75": "ee917300ba6c6be15b9a68328d31ef5886b2f4e1459c735feff58bc439ca7cfc",
    "100": "db284fd572b197b7003c8d2b223ddba291824ae11872f6a0d879e94b46eaf216",
}
TOKEN_SETTINGS = {
    "tokenizer_class": "PreTrainedTokenizerFast",
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "clean_up_tokenization_spaces": False,
}
CONFIG = json.loads(r"""{
  "architectures": [
    "Gen27W7ForCausalLM"
  ],
  "attn_dim": 384,
  "auto_map": {
    "AutoConfig": "modeling_w7.Gen27W7Config",
    "AutoModelForCausalLM": "modeling_w7.Gen27W7ForCausalLM"
  },
  "backout_layer": 12,
  "bos_token_id": 0,
  "canon_kernel": 8,
  "delta_dim": 128,
  "delta_heads": 2,
  "delta_write_gate": true,
  "dtype": "float32",
  "engram_buckets": 65536,
  "engram_dim": 32,
  "engram_layers": [
    5,
    12
  ],
  "engram_post": true,
  "engram_signed": true,
  "engram_tables": 6,
  "eos_token_id": 1,
  "gated_attn": true,
  "head_dim": 64,
  "hidden_size": 512,
  "intra_doc_mask": true,
  "lex_buckets": 262144,
  "lex_dim": 96,
  "lex_mid_inject": true,
  "lex_ple_rank": 48,
  "lex_tables": 10,
  "logit_calib": true,
  "loss_chunks": 4,
  "max_position_embeddings": 1000,
  "model_type": "gen27_w7_golfo",
  "moe_aux_weight": 0.005,
  "moe_expert_dim": 160,
  "moe_experts": 128,
  "moe_shared_dim": 576,
  "moe_topk": 6,
  "moe_weighted_balance": true,
  "morph_dim": 48,
  "morph_nnz": 249261,
  "morph_vocab_size": 20334,
  "mos_rank": 48,
  "num_attention_heads": 6,
  "num_hidden_layers": 18,
  "num_key_value_heads": 2,
  "num_kv_heads": 2,
  "pointer_dim": 128,
  "pointer_dist_buckets": 32,
  "pointer_heads": 4,
  "pointer_scale": 1.65,
  "readout_layers": [
    5,
    8
  ],
  "rosa_layer0": true,
  "rosa_mid_canon": true,
  "soft_xsa": true,
  "suffix_max_order": 16,
  "suffix_recency_decay": 0.5,
  "tie_word_embeddings": false,
  "transformers_version": "4.57.6",
  "unet_per_channel": true,
  "use_cache": false,
  "value_embeds": 2,
  "value_residual": true,
  "vocab_size": 16384,
  "z_loss_weight": 0.0001
}
""")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def memory_curve(lp, coeff, add, keep):
    """Marginal secuencial. Cada experto normaliza al multiplicar sus odds."""
    levels = np.asarray(ODDS, dtype=np.float64)[:, None, None]
    c = np.clip(coeff.astype(np.float64), 0, 1)[None]
    net = np.exp(lp.astype(np.float64))[None]
    probs = (c * net + levels * add[None]) / np.maximum(c + levels * (1 - c), 1e-100)
    probs[0] = net[0]
    logp = np.log(np.maximum(probs, 1e-100))
    anchor = logp[1]
    # No se incorpora el símbolo predicho hasta el paso siguiente.
    past = np.zeros_like(logp)
    past[:, :, 1:] = np.cumsum(((logp - anchor) * keep)[:, :, :-1], axis=2)
    past += np.log(PRIOR)[:, None, None]
    weights = past - np.logaddexp.reduce(past, axis=0)
    pred = np.logaddexp.reduce(weights + logp, axis=0)
    regret = ((anchor - pred) * keep).sum(1) / math.log(2)
    if regret.max() > 1.0000001 or not np.isfinite(pred).all():
        raise ArithmeticError("Cota de un bit por ventana incumplida")
    return anchor, pred


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def hf_source():
    path = Path(__file__).with_name("modeling_mambrino.py")
    content = path.read_text(encoding="utf-8")
    check(
        hashlib.sha256(content.encode()).hexdigest() == MODEL_SHA,
        "El lector no coincide con la versión del experimento",
    )
    return content


def configuration(cut):
    sizes, calibration = CUTS[cut][2:]
    return dict(
        CONFIG,
        model_type="mambrino",
        architectures=["MambrinoForCausalLM"],
        auto_map={
            "AutoConfig": "modeling_mambrino.Gen27W7Config",
            "AutoModelForCausalLM": "modeling_mambrino.MambrinoForCausalLM",
        },
        ngram_sizes=sizes,
        ck_percent=int(cut),
        ngram_calibration=calibration,
        source_repo=NG_REPO,
        source_revision=NG_REV,
        source_sha256=CUTS[cut][1],
        odds=list(ODDS),
        prior=list(PRIOR),
        final_weight_average=[0.8, 0.2] if cut == "100" else None,
    )


def module_files(folder, cfg, token=None):
    (folder / "modeling_mambrino.py").write_text(hf_source())
    save(folder / "config.json", cfg)
    if token is not None:
        shutil.copyfile(token, folder / "tokenizer.json")
        save(folder / "tokenizer_config.json", TOKEN_SETTINGS)


def load_hf(path, device):
    model, issues = AutoModelForCausalLM.from_pretrained(
        str(path),
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.float32,
        output_loading_info=True,
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        check(not issues.get(k), f"Error al cargar {k} {issues.get(k)}")
    return model.eval().to(device)


@torch.inference_mode()
def parity(net, batch):
    ids = batch[:, :-1]
    lp, x, mix = Gen27W7ForCausalLM.forward(net, ids, details=True)
    tab = net.tables()
    c, terms = ng_gate(tab, ids, lp, x, mix)
    y = batch[:, 1:]
    add = sparse_gather(tab, terms, y)
    target = lp.gather(2, y[..., None]).squeeze(-1).double().cpu().numpy()
    expected = memory_curve(
        target, c.cpu().numpy(), add.double().cpu().numpy(), y.cpu().numpy() >= 2
    )[1]
    out = net(ids).logits
    err = abs(expected - out.gather(2, y[..., None]).squeeze(-1).cpu().numpy()).max()
    check(err < 0.00015, f"Lectura distinta a la de desarrollo {err}")
    check(
        torch.isfinite(out).all() and out.logsumexp(-1).abs().max() < 1e-5,
        "Salida no normalizada",
    )
    cut = ids.size(1) // 2
    altered = ids.clone()
    altered[:, cut:] = ids[:, cut:].flip(-1)
    original = out[:, :cut].exp()
    changed = net(altered).logits[:, :cut].exp()
    drift = (changed - original).abs().sum(-1).max().item()
    check(drift < 1.0e-3, f"Deriva de prefijo {drift}")
    return {
        "max_logp_error": float(err),
        "max_l1_future": drift,
        "memory_hits": int((add > 0).sum()),
    }


def miniature_cfg():
    return dict(
        configuration("100"),
        hidden_size=64,
        num_hidden_layers=4,
        attn_dim=64,
        head_dim=16,
        num_kv_heads=2,
        vocab_size=256,
        max_position_embeddings=64,
        moe_experts=8,
        moe_expert_dim=32,
        moe_shared_dim=48,
        lex_buckets=257,
        lex_dim=8,
        lex_ple_rank=8,
        engram_layers=[1, 2],
        engram_buckets=127,
        engram_dim=8,
        morph_dim=16,
        morph_vocab_size=256,
        morph_nnz=256,
        mos_rank=16,
        readout_layers=[1, 2],
        backout_layer=2,
        delta_dim=32,
        pointer_dim=32,
        ngram_sizes={str(i): [1, 2] for i in range(3, 8)},
    )


@torch.no_grad()
def test_hf(device):
    torch.manual_seed(101)
    cfg = miniature_cfg()
    model = MambrinoForCausalLM(Gen27W7Config(**cfg)).eval()
    model.reset_parameters()
    model.morph_indices.copy_(torch.arange(256))
    model.morph_offsets.copy_(torch.arange(257))
    batch = torch.tensor(
        [
            [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] * 3,
            [1, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17] * 3,
        ]
    )
    tab = model.tables()
    for i in range(3, 8):
        k = str(i)
        h = context_key(batch[:1], i)[0, 7]
        tab["ng_ck" + k].fill_(h)
        tab["ng_pk" + k].copy_(h | torch.tensor([11, 12]))
        tab["ng_cs" + k].fill_(8)
        tab["ng_cb" + k].fill_(10)
        tab["ng_pa" + k].copy_(torch.tensor([3, 5]))
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "ck_test"
        folder.mkdir()
        module_files(folder, cfg)
        save_file(
            model.state_dict(),
            str(folder / "model.safetensors"),
            metadata={"format": "pt"},
        )
        loaded = load_hf(folder, device)
        x = batch.to(device)
        result = parity(loaded, x)
        check(result["memory_hits"] >= 4, "La memoria de prueba no actuó")
        a = loaded(x[:1]).logits
        torch.testing.assert_close(a, loaded(x).logits[:1], rtol=1.0e-5, atol=5.0e-5)
        for t in (1, 2, 9, 15, 30):
            torch.testing.assert_close(
                a[:, t - 1].exp(),
                loaded(x[:1, :t]).logits[:, -1].exp(),
                rtol=2e-4,
                atol=3e-6,
            )
        print(
            "OK",
            device,
            "· carga HF, causalidad, prefijos, posterior, masa y lote",
            result,
            flush=True,
        )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def header(stream):
    length = stream.read(8)
    size = int.from_bytes(length, "little")
    check(0 < size <= 1024**2, "Cabecera inesperada")
    raw = stream.read(size)
    return length + raw, json.loads(raw)


def trunk_header(spec):
    offset = 0
    decoded = {}
    for k, item in spec.items():
        if k.startswith("ng_"):
            continue
        if k == "__metadata__":
            decoded[k] = item
            continue
        a, b = item["data_offsets"]
        decoded[k] = dict(item, data_offsets=[offset, offset + b - a])
        offset += b - a
    data = json.dumps(decoded, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    return len(data).to_bytes(8, "little") + data


PILOT_FUSION = "96fbeddab7e859e777a73dd1caf727a205dbbcd599b6795d1c7ddd6eef7f34f6"


def fuse(end, early, output, expected=BASE_HASHES, expected_count=714224790):
    # Se recorren fragmentos de 4 MiB. Nunca se modifican los archivos de origen.
    with end.open("rb") as a, early.open("rb") as b, output.open("wb") as w:
        raw, spec = header(a)
        old, other = header(b)
        check(
            spec == other and raw == old, "Estructuras distintas entre el 75 y el 100 %"
        )
        base = trunk_header(spec)
        fused = hashlib.sha256(base)
        hashes = {cut: hashlib.sha256(base) for cut in ("100", "75")}
        w.write(raw)
        mixed = 0
        for key, item in spec.items():
            if key == "__metadata__":
                continue
            i, j = item["data_offsets"]
            check(a.tell() == i + len(raw) == b.tell(), "Orden inesperado")
            neural = not key.startswith("ng_")
            avg = (
                neural
                and item["dtype"] == "F32"
                and key != "morph_inv_cnt"
                and not key.endswith(".router_bias")
            )
            for pos in range(i, j, 4 * 1024**2):
                size = min(4 * 1024**2, j - pos)
                u, v = a.read(size), b.read(size)
                check(len(u) == len(v) == size, "Truncado")
                if neural:
                    hashes["100"].update(u)
                    hashes["75"].update(v)
                if avg:
                    x = np.frombuffer(u, "<f4")
                    y = np.frombuffer(v, "<f4")
                    z = np.float32(0.8) * x + np.float32(0.2) * y
                    check(np.isfinite(z).all(), "Peso no finito")
                    mixed += x.size
                    data = z.tobytes()
                    fused.update(data)
                    w.write(data)
                else:
                    if neural:
                        fused.update(u)
                    w.write(u)
        check(not a.read(1) and not b.read(1), "Datos sobrantes")
        check(
            {k: h.hexdigest() for k, h in hashes.items()} == expected,
            "Los pesos base difieren de la PR 212",
        )
        check(mixed == expected_count, "Número de parámetros fusionados inesperado")
        if expected == BASE_HASHES:
            check(
                fused.hexdigest() == PILOT_FUSION,
                "La fusión no reproduce el piloto de Mambrino",
            )
        return mixed


def architecture(cfg):
    with torch.device("meta"):
        net = MambrinoForCausalLM(Gen27W7Config(**cfg))
    return net


def validate_spec(spec, cfg):
    module = architecture(cfg)
    params = dict(module.named_parameters())
    types = {torch.float32: "F32", torch.int64: "I64", torch.int32: "I32"}
    state = module.state_dict()
    check(
        set(state) == set(spec) - {"__metadata__"},
        "Hay tensores ausentes o adicionales",
    )
    for k, t in state.items():
        check(
            list(t.shape) == spec[k]["shape"] and types[t.dtype] == spec[k]["dtype"],
            f"Forma incompatible en {k}",
        )
    check(sum(v.numel() for v in params.values()) == 714229534, "Recuento inesperado")
    check(
        sum(v.numel() for k, v in params.items() if not k.startswith("ng_"))
        == 714224790,
        "Tronco incorrecto",
    )
    for k, t in state.items():
        avg = (
            not k.startswith("ng_")
            and t.dtype == torch.float32
            and k != "morph_inv_cnt"
            and not k.endswith(".router_bias")
        )
        check(
            avg == (k in params and not k.startswith("ng_")),
            f"Error en máscara de fusión {k}",
        )


def test_fusion():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        sha = {}
        for i, k in enumerate(("100", "75")):
            state = {
                "a": torch.tensor([2.0, -3.0]) + i,
                "a.router_bias": torch.tensor([0.1]) + i,
                "id": torch.tensor([1, 2]),
            }
            tmp = folder / "trunk"
            save_file(state, str(tmp), metadata={"format": "pt"})
            sha[k] = digest(tmp)
            state.update(
                {
                    "ng_g1.weight": torch.ones(2, 2) + i,
                    "ng_ck4": torch.tensor([3]),
                    "ng_pa4": torch.tensor([2], dtype=torch.int32),
                }
            )
            save_file(state, str(folder / k), metadata={"format": "pt"})
        out = folder / "mix"
        fuse(folder / "100", folder / "75", out, sha, 2)
        from safetensors.torch import load_file

        result = load_file(str(out))
        torch.testing.assert_close(result["a"], torch.tensor([2.2, -2.8]))
        torch.testing.assert_close(result["a.router_bias"], torch.tensor([0.1]))
        torch.testing.assert_close(result["ng_g1.weight"], torch.ones(2, 2))
    print("OK · fusión en disco y conservación de la compuerta", flush=True)


def fetch(cut, part):
    size, sha = CUTS[cut][:2]
    ck = f"ck_{int(cut):03d}"
    url = f"https://huggingface.co/{NG_REPO}/resolve/{NG_REV}/{ck}/model.safetensors"
    check(not part.is_symlink(), "Descarga no segura")
    have = part.stat().st_size if part.exists() else 0
    check(have <= size, f"Aparta el parcial de tamaño incorrecto {part}")
    if have < size:
        check(
            shutil.disk_usage(ROOT).free > size - have + 300_000_000,
            "Falta espacio libre",
        )
        print("Descarga", ck, "·", round((size - have) / 1e9, 2), "GB", flush=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "4",
                "--max-filesize",
                str(size),
                "--connect-timeout",
                "40",
                "--speed-limit",
                "1024",
                "--speed-time",
                "180",
                "-C",
                "-",
                "-o",
                str(part),
                url,
            ],
            check=True,
        )
    check(
        part.stat().st_size == size and digest(part) == sha,
        f"Huella incorrecta en {part}. Aparta solo ese parcial y reintenta.",
    )
    with part.open("rb") as f:
        validate_spec(header(f)[1], configuration(cut))


def export(cut, token):
    ck = f"ck_{int(cut):03d}"
    target = HF / ck
    manifest = ROOT / (ck + ".json")
    if manifest.exists():
        record = read(manifest)
        check(
            record["source"] == CUTS[cut][1]
            and record["script"] == digest(Path(__file__)),
            f"Versión distinta en {ck}",
        )
        for k, v in record["files"].items():
            check(digest(target / k) == v, f"Ha cambiado {ck}/{k}")
        print("Exportación recuperada", ck, flush=True)
        return record
    target.mkdir(exist_ok=True)
    check(
        not target.is_symlink() and not any(target.iterdir()),
        f"Revisa el directorio sin manifiesto {target}",
    )
    part = ROOT / (ck + ".part")
    fetch(cut, part)
    cfg = configuration(cut)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        work = Path(temp)
        module_files(work, cfg, token)
        model = work / "model.safetensors"
        if cut == "100":
            print(
                "Fusionando el tronco de 100 y 75, verificando los dos hashes de Neorichi",
                flush=True,
            )
            check(
                shutil.disk_usage(ROOT).free > CUTS[cut][0] + 300_000_000,
                "Falta espacio para el modelo fusionado",
            )
            fuse(part, HF / "ck_075" / "model.safetensors", model)
        else:
            os.link(part, model)
        record = {
            "source": CUTS[cut][1],
            "files": {f.name: digest(f) for f in work.iterdir()},
            "script": digest(Path(__file__)),
            "preparation_s": time.monotonic() - start,
        }
        work.rename(target)
    save(manifest, record)
    part.unlink()
    print("Exportado", ck, record["files"]["model.safetensors"], flush=True)
    return record


def upstream():
    repo = ROOT / "parametro-golfo"

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            clone = Path(temp) / "project"
            subprocess.run(["git", "init", "-q", str(clone)], check=True)
            for cmd in (
                ["fetch", "--depth=1", "--no-tags", OFFICIAL_REPO, OFFICIAL],
                ["checkout", "--detach", "-q", OFFICIAL],
            ):
                subprocess.run(["git", "-C", str(clone), *cmd], check=True)
            clone.rename(repo)
    check(
        git("rev-parse", "HEAD") == OFFICIAL and not git("status", "--porcelain"),
        "El evaluador local no corresponde a la revisión fijada",
    )
    token = repo / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    check(digest(token) == TOKEN_SHA, "Tokenizador distinto")
    for path in (
        "tokenizer/spanislm-16k-baseline/verify.py",
        "evals/bpb_heldout/tools/verify_bpb_heldout.py",
    ):
        subprocess.run([sys.executable, str(repo / path)], cwd=repo, check=True)
    return repo, token


def versions():
    from packaging.version import Version

    names = ["torch", "numpy", "transformers", "safetensors", "lm_eval", "datasets"]
    libs = {n: version(n) for n in names}
    check(
        libs["lm_eval"] == "0.4.13"
        and Version("4.57") <= Version(libs["transformers"]) < Version("5")
        and Version(libs["datasets"]) < Version("4.5"),
        "Se requiere lm_eval[hf]==0.4.13, transformers>=4.57,<5 y datasets<4.5",
    )
    return libs


def evaluate(repo, only_final=False):
    cmd = [
        sys.executable,
        str(repo / "evals/bpb_heldout/tools/evaluar_ejecucion.py"),
        str(HF),
        "--salida",
        str(RESULTS),
        "--batch-size",
        "1",
        "--device",
        "cuda",
        "--model-args-extra",
        "dtype=float32,trust_remote_code=True",
    ]
    if only_final:
        cmd += ["--cortes", "ck_100"]
    subprocess.run(cmd, cwd=repo, check=True)
    return read(RESULTS / "evolucion_bpb.json")


def package(repo, summary, meta):
    check(
        summary["completo"] and summary["examen_version"] == "v1.2-2026-12-28",
        "Examen incompleto o versión incorrecta",
    )
    scores = {}
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        dst = Path(temp) / "baciyelmo-s101"
        subprocess.run(
            [
                sys.executable,
                str(repo / "leaderboard/preparar_envio.py"),
                "--nombre",
                dst.name,
                "--run",
                str(HF),
                "--eval",
                str(RESULTS),
                "--salida",
                str(dst),
            ],
            cwd=repo,
            check=True,
        )
        for row in summary["cortes"]:
            ck = row["corte"]
            result = read(dst / "bpb" / (ck + ".json"))
            for lang in ("es", "ca", "gl", "eu"):
                name = "spanislm_bpb_" + lang
                check(
                    float(row[lang])
                    == float(result["results"][name]["bits_per_byte,none"]),
                    "Resultado filtrado incompatible",
                )
            scores[ck] = {
                "results": result,
                "bpb": {k: row[k] for k in ("es", "ca", "gl", "eu", "ponderado")},
            }
    check(set(scores) == {f"ck_{int(n):03d}" for n in CUTS}, "Faltan cortes")
    report = dict(
        meta,
        status="complete",
        exam="v1.2",
        scores=scores,
        weighted=scores["ck_100"]["bpb"]["ponderado"],
    )
    content = json.dumps(report, ensure_ascii=False)
    check(
        not any(s in content for s in ("/home/", "/root/", "/Users/", "hf_token")),
        "El paquete contiene una ruta privada",
    )
    save(PACKAGE, report)
    print("Informe listo", PACKAGE, "· BPB final", report["weighted"], flush=True)


def run():
    check(torch.cuda.is_available(), "Se requiere la máquina con GPU")
    check(shutil.which("curl") and shutil.which("git"), "Faltan curl o git")
    libs = versions()
    HF.mkdir(parents=True, exist_ok=True)
    ident = {
        "script": digest(Path(__file__)),
        "official": OFFICIAL,
        "versions": libs,
        "device": torch.cuda.get_device_name(),
        "batch": 1,
        "precision": "float32",
        "context": 1000,
    }
    print("Examen Baciyelmo", ident, flush=True)
    manifest = ROOT / "serie.json"
    if manifest.exists():
        check(ident == read(manifest), "La serie guardada usa otra configuración")
    else:
        check(
            not PACKAGE.exists(),
            f"Aparta el informe anterior {PACKAGE} antes de empezar",
        )
        check(
            shutil.disk_usage(ROOT).free >= 34_000_000_000,
            "Se recomiendan 34 GB libres para los cinco cortes y los temporales",
        )
        save(manifest, ident)
    repo, token = upstream()
    out = {
        **ident,
        "exports": {},
        "sources": {"repo": NG_REPO, "revision": NG_REV, "base_sha": BASE_HASHES},
        "recipe": "fusion_bayes",
        "fusion_sha256_without_ng": PILOT_FUSION,
        "seed_inherited": 101,
        "trainable_total": 714229534,
        "new_training_steps": 0,
        "fusion_flops": 3 * 714224790,
        "description": "PR 246 congelada con posterior por ventana en todos los cortes. Media 80/20 de parámetros neuronales solo al cierre.",
    }
    for cut in ("75", "100", "10", "25", "50"):
        ck = f"ck_{int(cut):03d}"
        out["exports"][ck] = export(cut, token)
        if cut == "100":
            # Ensayo de carga del modelo real antes de invocar el examen.
            path = HF / ck
            tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            net = load_hf(path, "cuda")
            example = tok(
                "La casa de la montaña está al lado de la casa de la montaña. " * 3,
                return_tensors="pt",
            ).input_ids.to("cuda")
            out["parity"] = parity(net, example)
            print("Paridad de inferencia", out["parity"], flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()
            print("Evaluando primero ck_100", flush=True)
            evaluate(repo, True)
    print(
        "Comprobando los cinco cortes. El evaluador reutiliza los resultados válidos.",
        flush=True,
    )
    summary = evaluate(repo)
    package(repo, summary, out)


def main():
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("test", "evaluar"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    test_fusion()
    test_hf("cpu")
    if torch.cuda.is_available():
        test_hf("cuda")
    if args.command == "evaluar":
        ROOT.mkdir(exist_ok=True, parents=True)
        with (ROOT / "examen.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Ya hay un examen de Baciyelmo en marcha.") from None
            run()


if __name__ == "__main__":
    main()
