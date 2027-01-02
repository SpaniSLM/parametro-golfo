"""Pruebas unitarias en CPU para Memoria Exacta v3 (BPE + léxico + frases singleton + bayesiano causal)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
V5_DIR = ROOT / "investigacion" / "v5"
if str(V5_DIR) not in sys.path:
    sys.path.insert(0, str(V5_DIR))

from memoria_v2 import build_csr_exact64_tables, inject_memv2_into_modeling_file
from memoria_v3 import (
    build_v3_prefix_indices,
    byte_words_and_merges,
    compute_bpe_safe_conflicts,
    inject_memv3_into_modeling_file,
    pack_bpe_and_flags,
)
from modeling_v5 import GolfoTitanV5ForCausalLM, build_tokenizer_tables_v5, make_v5_config


class TestMemoriaV3(unittest.TestCase):
    def test_v3_causality_batch_independence_and_normalization(self):
        tok_path = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
        vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
        tok_tbls = build_tokenizer_tables_v5(vocab)
        words, merges = byte_words_and_merges(tok_path)
        safe_mask = compute_bpe_safe_conflicts(merges, words)
        rules = pack_bpe_and_flags(words, safe_mask)

        torch.manual_seed(7)
        cfg = make_v5_config(
            "v5_tiny",
            morph_vocab_size=int(tok_tbls["morph_vocab_size"]),
            morph_nnz=int(tok_tbls["morph_nnz"]),
            canon_vocab_size=int(tok_tbls["canon_vocab_size"]),
        )
        net = GolfoTitanV5ForCausalLM(cfg).eval()
        net.load_tokenizer_tables(tok_tbls)

        rng = np.random.default_rng(123)
        rows = rng.integers(10, 500, size=(12, 40), dtype=np.int64)
        rows[:, 0] = 1
        rows[:, 20] = 1
        # Repetir una frase singleton larga para disparar el tracker de persistencia
        phrase = np.array([100, 101, 102, 103, 104, 105, 106, 107, 108, 109], dtype=np.int64)
        rows[0, 2:12] = phrase

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            base_ck = td / "base_v2"
            base_ck.mkdir()
            net.save_pretrained(base_ck, safe_serialization=True)

            # Inyectar v2 -> v3
            tbl_dir = td / "t_v2"
            info = build_csr_exact64_tables(rows, np.arange(12), tbl_dir, orders=(3, 4), minc=2)
            inject_memv2_into_modeling_file(V5_DIR / "modeling_v5.py", base_ck / "modeling_v5_memv2.py")

            v3_ck = td / "ck_v3"
            v3_ck.mkdir()
            inject_memv3_into_modeling_file(base_ck / "modeling_v5_memv2.py", v3_ck / "modeling_v5_memv3.py")

            # Construir índice v3 sobre las 12 filas sintéticas
            emitted = {}

            def cb(stop, idx_u64, edges_i64):
                emitted["idx"] = idx_u64.copy()
                emitted["edges"] = edges_i64.copy()

            build_v3_prefix_indices(rows, [12], words, cb)

            # Empaquetar en 1 safetensors para prueba HF
            sd = load_file(str(base_ck / "model.safetensors"))
            sd["mv2_rare_mask"] = torch.from_numpy(np.load(tbl_dir / "rare_mask.npy"))
            for o in (3, 4):
                for pfx in ("ck", "cb", "cs", "coff", "ptok", "pa"):
                    sd[f"mv2_{pfx}{o}"] = torch.from_numpy(np.load(tbl_dir / f"{pfx}_{o}.npy"))
            # Inicializar gate v2
            sd["mv2_gate.tau_proj.weight"] = torch.zeros(1, 15)
            sd["mv2_gate.tau_proj.bias"] = torch.zeros(1)
            sd["mv2_gate.mlp1.weight"] = torch.zeros(64, 19)
            sd["mv2_gate.mlp1.bias"] = torch.zeros(64)
            sd["mv2_gate.mlp2.weight"] = torch.zeros(4, 64)
            sd["mv2_gate.mlp2.bias"] = torch.zeros(4)
            sd["mv2_gate.mix_proj.weight"] = torch.zeros(4, 12)
            sd["mv2_gate.state_u.weight"] = torch.zeros(24, cfg.hidden_size)
            sd["mv2_gate.state_v.weight"] = torch.zeros(4, 24)
            sd["mv2_gate.disc_raw"] = torch.full((2,), -1.5)
            sd["mv2_gate.poe_alpha_raw"] = torch.tensor(0.0)
            sd["mv3_index"] = torch.from_numpy(emitted["idx"].view(np.int64))
            sd["mv3_edges"] = torch.from_numpy(emitted["edges"].astype(np.int64))
            sd["mv3_bpe"] = rules["mv3_bpe"]
            sd["mv3_flags"] = rules["mv3_flags"]
            sd["mv3_utf8_next"] = rules["mv3_utf8_next"]
            sd["mv3_utf8_allowed"] = rules["mv3_utf8_allowed"]
            save_file(sd, str(v3_ck / "model.safetensors"))

            cdict = json.loads((base_ck / "config.json").read_text(encoding="utf-8"))
            cdict["model_type"] = "golfo_titan_v5_memv3"
            cdict["mv2_orders"] = [3, 4]
            cdict["mv2_sizes"] = {str(o): [info["entries"][str(o)]["n_ctx"], info["entries"][str(o)]["n_par"]] for o in (3, 4)}
            cdict["mv2_gate_hidden"] = 64
            cdict["mv2_state_rank"] = 24
            cdict["mv2_mix_dim"] = 12
            cdict["mv3_records"] = int(emitted["idx"].size)
            cdict["mv3_edges"] = int(emitted["edges"].size)
            cdict["mv3_utf8_states"] = int(rules["utf8_n_states"])
            cdict["mv3_utf8_unknown"] = int(rules["utf8_unknown_idx"])
            cdict["auto_map"] = {
                "AutoConfig": "modeling_v5_memv3.GolfoTitanV5ConfigMemV3",
                "AutoModelForCausalLM": "modeling_v5_memv3.GolfoTitanV5ForCausalLMMemV3",
            }
            (v3_ck / "config.json").write_text(json.dumps(cdict, indent=2), encoding="utf-8")

            m = AutoModelForCausalLM.from_pretrained(str(v3_ck), trust_remote_code=True, dtype=torch.float32).eval()

            x = torch.tensor([rows[0, :30], rows[1, :30]], dtype=torch.long)
            x_fut = x.clone()
            x_fut[:, 15:] = 777
            with torch.no_grad():
                l2 = m(x).logits
                l1 = m(x[:1]).logits
                lf = m(x_fut).logits

            future_diff = float((l2[:, :15] - lf[:, :15]).abs().max().item())
            batch_diff = float((l2[:1] - l1).abs().max().item())
            lse_err = float(l2.logsumexp(dim=-1).abs().max().item())
            self.assertEqual(future_diff, 0.0, f"Fuga futura en v3: {future_diff}")
            self.assertLess(batch_diff, 1e-4, f"Dependencia de lote en v3: {batch_diff}")
            self.assertLess(lse_err, 1e-5, f"Mala normalización en v3: {lse_err}")


if __name__ == "__main__":
    unittest.main()
