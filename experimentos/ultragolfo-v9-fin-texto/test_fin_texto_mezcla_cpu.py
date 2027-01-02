"""Prueba en CPU de E7+M con un GolfoUltra de juguete (código propio, no el del autor): carga real por
AutoModelForCausalLM + trust_remote_code con imports relativos en cadena (mezcla -> fin_texto -> golfo_ultra ->
configuration), carpeta plana con prev__model.safetensors y config del ck_075 incrustado, y la descarga parcial de
leaderboard/verificar.py (solo config.json, *.safetensors* y *.py).
Uso: python -I test_mezcla_cpu.py DIR_CON_modeling_fin_texto.py DIR_CON_modeling_fin_texto_mezcla.py"""
import fnmatch, hashlib, json, math, os, shutil, sys, tempfile
from pathlib import Path
import torch

E7DIR, E7MDIR = Path(sys.argv[1]), Path(sys.argv[2])
tmp = Path(tempfile.mkdtemp()); os.environ["HF_MODULES_CACHE"] = str(tmp / "mods")
CFG = '''
from transformers import PretrainedConfig
class GolfoUltraConfig(PretrainedConfig):
    model_type = "golfo_ultra"
    def __init__(self, vocab_size=64, hidden_size=16, **kwargs):
        self.vocab_size = vocab_size; self.hidden_size = hidden_size
        super().__init__(**kwargs)
'''
MOD = '''
import torch, torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from .configuration_golfo_ultra import GolfoUltraConfig
class GolfoUltraOutput(CausalLMOutputWithPast):
    pass
class GolfoUltraForCausalLM(PreTrainedModel):
    config_class = GolfoUltraConfig
    base_model_prefix = "golfo_ultra"
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        h = self.embed_tokens(input_ids).cumsum(1) / torch.arange(1, input_ids.size(1) + 1).unsqueeze(-1)
        logits = self.head(h).log_softmax(-1)
        logits[..., 1] = logits[..., 1] + 2.0
        logits = logits - logits.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=logits)
GolfoUltraForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''
def paquete(d):
    d.mkdir(parents=True); (d / "configuration_golfo_ultra.py").write_text(CFG); (d / "modeling_golfo_ultra.py").write_text(MOD)
src = tmp / "src" / "ck_toy"; paquete(src)
sys.path.insert(0, str(tmp / "src"))
import importlib
cm = importlib.import_module("ck_toy.configuration_golfo_ultra"); mm = importlib.import_module("ck_toy.modeling_golfo_ultra")
pesos = {}
for nombre, semilla in (("ck_100", 0), ("ck_075", 1)):
    torch.manual_seed(semilla); m = mm.GolfoUltraForCausalLM(cm.GolfoUltraConfig()); w = tmp / ("w_" + nombre); m.save_pretrained(w)
    c = json.loads((w / "config.json").read_text())
    c["auto_map"] = {"AutoConfig": "configuration_golfo_ultra.GolfoUltraConfig", "AutoModelForCausalLM": "modeling_golfo_ultra.GolfoUltraForCausalLM"}
    pesos[nombre] = (w / "model.safetensors", c)
def carpeta(raiz, nombre, cfg, extra=()):
    d = raiz / nombre; paquete(d)
    os.symlink(pesos["ck_075" if nombre.startswith("ck_075") else "ck_100"][0], d / "model.safetensors")
    for a, b in extra: (d / a).symlink_to(b) if isinstance(b, Path) and b.suffix == ".safetensors" else shutil.copy(b, d / a)
    (d / "config.json").write_text(json.dumps(cfg)); return d
from transformers import AutoModelForCausalLM
def carga(d, cache):
    # En la prueba, un nombre de carpeta distinto por variante evita colisiones en transformers_modules; en GPU se usa
    # además un proceso y un HF_MODULES_CACHE por variante.
    return AutoModelForCausalLM.from_pretrained(str(d), trust_remote_code=True, dtype=torch.float32).eval()
c100, c075 = pesos["ck_100"][1], pesos["ck_075"][1]
pub100 = carga(carpeta(tmp / "pub", "ck_100_pub", c100), "m_pub")
pub075 = carga(carpeta(tmp / "pub", "ck_075_pub", c075), "m_pub075")
def cfg_e7(**k):
    c = dict(c100, **k); c["auto_map"] = dict(c100["auto_map"]); return c
e7cfg = cfg_e7(e7_pen_especiales=math.log(256)); e7cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto.GolfoUltraFinTexto"
e7 = carga(carpeta(tmp / "e7", "ck_100_e7", e7cfg, [("modeling_fin_texto.py", E7DIR / "modeling_fin_texto.py")]), "m_e7")
def e7m_dir(raiz, alpha, nombre):
    c = cfg_e7(e7_pen_especiales=math.log(256), e7_mezcla_prev=alpha, e7_prev_config=c075)
    c["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto_mezcla.GolfoUltraFinTextoMezcla"
    return carpeta(raiz, nombre, c, [("modeling_fin_texto.py", E7DIR / "modeling_fin_texto.py"),
                                       ("modeling_fin_texto_mezcla.py", E7MDIR / "modeling_fin_texto_mezcla.py"),
                                       ("prev__model.safetensors", pesos["ck_075"][0])])
m0 = carga(e7m_dir(tmp / "e7m0", 0.0, "ck_100_e7m0"), "m_e7m0")
dm = e7m_dir(tmp / "e7m", 0.05, "ck_100_e7m"); m5 = carga(dm, "m_e7m")
# descarga parcial como verificar.py: config.json, *.safetensors* y *.py
ver = tmp / "ver" / "ck_100_ver"; ver.mkdir(parents=True)
for f in dm.iterdir():
    rel = "ck_100/" + f.name  # patrones de verificar.py sobre la ruta del Hub
    if any(fnmatch.fnmatch(rel, p) for p in ("ck_100/config.json", "ck_100/*.safetensors*", "ck_100/*.py")):
        shutil.copy(f.resolve(), ver / f.name)
mv = carga(ver, "m_ver")
g = torch.Generator().manual_seed(123); x = torch.randint(2, 64, (3, 40), generator=g)
with torch.no_grad():
    l100, l075, le7, l0, l5, lv = (m(x).logits for m in (pub100, pub075, e7, m0, m5, mv))
    ref = torch.logaddexp(l100.double() + math.log(0.95), l075.double() + math.log(0.05)); ref = ref - ref.logsumexp(-1, keepdim=True)
    ref[..., :2] -= math.log(256); ref = ref - ref.logsumexp(-1, keepdim=True)
    xf = x.clone(); xf[:, 20:] = torch.randint(2, 64, (3, 20), generator=g)
    fut = (m5(xf).logits[:, :20] - l5[:, :20]).abs().max().item(); lote = (m5(x[:1]).logits - l5[:1]).abs().max().item()
    loss = m5(x, labels=x).loss.item(); nll = -l5[:, :-1].gather(-1, x[:, 1:, None]).mean().item()
cargado = next(p for p in (tmp / "mods").rglob("modeling_fin_texto_mezcla.py") if "ck_100_e7m" in str(p) and "e7m0" not in str(p))
res = {"clases": [type(m).__name__ for m in (pub100, pub075, e7, m0, m5, mv)],
       "prev_submodulo": "prev075" in m5._modules and "prev075" not in m0._modules,
       "alpha0_vs_e7": (l0 - le7).abs().max().item(),
       "e7m_vs_float64_p": (l5.double().exp() - ref.exp()).abs().max().item(),
       "e7m_vs_float64_logp": (l5.double() - ref).abs().max().item(),
       "logsumexp": l5.logsumexp(-1).abs().max().item(), "futuro": fut, "lote": lote,
       "descarga_verificar_vs_local": (lv - l5).abs().max().item(), "loss_coherente": abs(loss - nll),
       "sha_modulo_cargado_igual": hashlib.sha256(cargado.read_bytes()).hexdigest() == hashlib.sha256((E7MDIR / "modeling_fin_texto_mezcla.py").read_bytes()).hexdigest(),
       "mezcla_cambia_salida": (l5 - le7).abs().max().item()}
ok = (res["prev_submodulo"] and res["alpha0_vs_e7"] == 0.0 and res["e7m_vs_float64_p"] <= 1e-6 and res["e7m_vs_float64_logp"] <= 1e-5
      and res["logsumexp"] <= 1e-5 and res["futuro"] == 0.0 and res["lote"] <= 1e-6 and res["descarga_verificar_vs_local"] == 0.0
      and res["loss_coherente"] < 1e-5 and res["sha_modulo_cargado_igual"] and res["mezcla_cambia_salida"] > 1e-3)
print(json.dumps(res, indent=1)); print("TODO_OK" if ok else "FALLO"); shutil.rmtree(tmp); sys.exit(0 if ok else 1)
