"""Build the three-route inference module from reviewed source files.

Only the model code and config of the last checkpoint change. No data,
device, network access or model loading is required to build the reader.
"""
import argparse
from pathlib import Path
import tempfile

from embalar import dump, link_or_copy, load, module, sha

CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
ROUTES = {"weights": [0.5, 0.25, 0.25], "passes": ["nominal", "swap_last", "one_more"]}


def replace(s, pattern, replacement, n=1):
    if s.count(pattern) != n:
        raise ValueError(f"Unrecognized model revision near {pattern!r}")
    return s.replace(pattern, replacement)


def transform(original, tail, focus):
    """Thread a route argument through the reader, network, blocks and dispatch."""
    s = original.decode("utf-8")
    n = 2 if focus else 1
    parent = "IberiaMareaFoco" if focus else "IberiaMareaLector"
    if not s.rstrip().endswith("pass") or f"\nclass {parent}(" not in s:
        raise ValueError("Unexpected reader")
    # Keep route=0 as the default in all the original functions. The new
    # class chooses routes explicitly. All other forward calls are unchanged.
    s = replace(s, "labels=None, neural_only=False, **kwargs):",
                "labels=None, neural_only=False, route=0, **kwargs):", n)
    s = replace(s, "parts = self.row_distribution(x, neural_only)",
                "parts = self.row_distribution(x, neural_only, route)", n)
    s = replace(s, "def row_distribution(self, x, neural_only):",
                "def row_distribution(self, x, neural_only, route=0):")
    s = replace(s, "x, aux=False, use_grouped_mm=False\n",
                "x, aux=False, use_grouped_mm=False, route=route\n")
    # These three multiline signatures also cover the two-stream network.
    for marker in ("    def _route_moe(\n", "    def distributions(\n", "self._route_moe(zn,"):
        at = s.index(marker)
        if marker.startswith("self."):
            at = s.rindex("    def forward(\n", 0, at)
        end = s.index("\n    ):", at)
        if not s[:end].endswith(",") or "route: int" in s[at:end]:
            raise ValueError("Unexpected signature")
        s = s[:end] + "\n        route: int = 0," + s[end:]
    s = replace(s, "\n            )\n            balance = balance + bl",
                ", route=route\n            )\n            balance = balance + bl")
    s = replace(s, "self._route_moe(zn, tok_bal_w=",
                "self._route_moe(zn, route=route, tok_bal_w=")
    s = replace(s, "k = self.moe_topk\n", "k = self.moe_topk + int(route == 2)\n")
    s = replace(s, "_, top_idx = sel_scores.topk(k, dim=-1)",
                "top_idx = route_indices(sel_scores, self.moe_topk, route)")
    # Each sorted slot maps back to one token. Derive the number of selected
    # slots from the actual dispatch, including the extra expert on route 2.
    s = replace(s, "order // self.moe_topk", "order // (n // x.size(0))")
    out = (s.rstrip() + "\n\n" + tail.decode("utf-8").rstrip() +
           f"\n\n\nclass IberiaMareaRutas(RouteReadout, {parent}):\n    pass\n")
    compile(out, "modeling_marea.py", "exec")
    return out.encode("utf-8")


def assemble(base, out, reference, reader, routes, focus=None):
    if out.exists() or not out.parent.is_dir():
        raise ValueError("Select a new output directory under an existing folder")
    plain = module(reference, reader)
    last = plain if focus is None else (
        plain.rstrip()+b"\n\n"+focus.read_bytes().rstrip()+
        b"\n\n\nclass IberiaMareaFoco(FocusMixin, IberiaMareaLector):\n    pass\n")
    code = transform(last, routes.read_bytes(), focus is not None)
    root = out.parent
    with tempfile.TemporaryDirectory(dir=root, prefix="routes-") as temp:
        stage = Path(temp)/"model"
        for cut in CUTS:
            src = base/cut
            dst = stage/cut
            dst.mkdir(parents=True)
            final = cut == "ck_100"
            if (src/"modeling_marea.py").read_bytes() != (last if final else plain):
                raise ValueError(f"Unrecognized original code for {cut}")
            graph = load(base/(cut+"_graph.json"))
            if graph["module_sha256"] != sha(src/"modeling_marea.py"):
                raise ValueError("Wrong source fingerprint")
            layout = "model.safetensors.index.json"
            files = set(load(src/layout)["weight_map"].values())
            if len(files) != 3 + int(final and focus is not None):
                raise ValueError("Wrong shard count")
            files.update((layout, "tokenizer_config.json", "tokenizer.json"))
            if final:
                cfg = load(src/"config.json")
                if not 0 < cfg["moe_topk"] < cfg["moe_experts"]:
                    raise ValueError("Expected sparse experts")
                cfg.update(architectures=["IberiaMareaRutas"], inference_routes=ROUTES)
                cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_marea.IberiaMareaRutas"
                dump(dst/"config.json", cfg)
                (dst/"modeling_marea.py").write_bytes(code)
                graph.update(module_sha256=sha(dst/"modeling_marea.py"))
            else:
                files.update(("config.json", "modeling_marea.py"))
            for name in sorted(files):
                if Path(name).name != name or not (src/name).is_file():
                    raise ValueError("Invalid source file")
                link_or_copy(src/name, dst/name)
            dump(stage/(cut+"_graph.json"), graph)
        if focus is not None:
            link_or_copy(base/"focus.json", stage/"focus.json")
        stage.rename(out)
    print("Routed reader", sha(out/"ck_100"/"modeling_marea.py"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for k, f in (("reference", "modeling_marea"), ("reader", "lectura"), ("routes", "rutas")):
        p.add_argument("--"+k, type=Path, default=Path(__file__).with_name(f+".py"))
    p.add_argument("--focus", type=Path)
    a = p.parse_args()
    assemble(a.base, a.out, a.reference, a.reader, a.routes, a.focus)
