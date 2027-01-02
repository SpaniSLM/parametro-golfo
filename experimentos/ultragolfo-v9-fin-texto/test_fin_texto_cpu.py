"""Prueba en CPU del envoltorio con un GolfoUltra de juguete (código propio, no el del autor).
Carga real por AutoModelForCausalLM + trust_remote_code, con import relativo, como en lm-eval."""
import json, math, os, shutil, sys, tempfile
from pathlib import Path
import torch

BORRADOR = Path(sys.argv[1])
tmp = Path(tempfile.mkdtemp()); ck = tmp / "ck_100"; ck.mkdir()
os.environ["HF_MODULES_CACHE"] = str(tmp / "mods")
(ck / "configuration_golfo_ultra.py").write_text('''
from transformers import PretrainedConfig
class GolfoUltraConfig(PretrainedConfig):
    model_type = "golfo_ultra"
    def __init__(self, vocab_size=64, hidden_size=16, **kwargs):
        self.vocab_size = vocab_size; self.hidden_size = hidden_size
        super().__init__(**kwargs)
''')
(ck / "modeling_golfo_ultra.py").write_text('''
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
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        h = self.emb(input_ids).cumsum(1) / torch.arange(1, input_ids.size(1) + 1).unsqueeze(-1)  # causal
        logits = self.head(h).log_softmax(-1)
        logits[..., 1] = logits[..., 1] + 2.0   # mucha masa en <eos>, como caso duro
        logits = logits - logits.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=logits)
GolfoUltraForCausalLM.register_for_auto_class("AutoModelForCausalLM")
''')
shutil.copy(BORRADOR / "modeling_fin_texto.py", ck / "modeling_fin_texto.py")
sys.path.insert(0, str(tmp))  # solo para construir el juguete y guardar sus pesos
import importlib
cfgmod = importlib.import_module("ck_100.configuration_golfo_ultra")
modmod = importlib.import_module("ck_100.modeling_golfo_ultra")
torch.manual_seed(0)
toy = modmod.GolfoUltraForCausalLM(cfgmod.GolfoUltraConfig())
w = tmp / "w"; toy.save_pretrained(w)
shutil.copy(w / "model.safetensors", ck / "model.safetensors")
cfg = json.loads((w / "config.json").read_text())
base_cfg = dict(cfg, auto_map={"AutoConfig": "configuration_golfo_ultra.GolfoUltraConfig",
                               "AutoModelForCausalLM": "modeling_golfo_ultra.GolfoUltraForCausalLM"})
from transformers import AutoModelForCausalLM

def carga(extra, arch):
    c = dict(base_cfg, **extra)
    if arch:
        c["auto_map"] = dict(c["auto_map"], AutoModelForCausalLM="modeling_fin_texto.GolfoUltraFinTexto")
    (ck / "config.json").write_text(json.dumps(c))
    return AutoModelForCausalLM.from_pretrained(str(ck), trust_remote_code=True, dtype=torch.float32).eval()

pub = carga({}, False)
off = carga({}, True)
on = carga({"e7_pen_especiales": math.log(256)}, True)
assert type(off).__name__ == "GolfoUltraFinTexto" and type(pub).__name__ == "GolfoUltraForCausalLM"
g = torch.Generator().manual_seed(123)
x = torch.randint(2, 64, (2, 50), generator=g)
with torch.no_grad():
    lp_pub, lp_off, lp_on = pub(x).logits, off(x).logits, on(x).logits
    ref = lp_pub.double().clone(); ref[..., :2] -= math.log(256); ref = ref - ref.logsumexp(-1, keepdim=True)
    y = x[:, 1:]
    gan = (lp_on[:, :-1].gather(-1, y[..., None]) - lp_pub[:, :-1].gather(-1, y[..., None])).squeeze(-1)
    xf = x.clone(); xf[:, 25:] = torch.randint(2, 64, (2, 25), generator=g)
    fut = (on(xf).logits[:, :25] - lp_on[:, :25]).abs().max().item()
    loss_on = on(x, labels=x).loss.item()
res = {"identidad_apagado": (lp_off - lp_pub).abs().max().item(),
       "rama_vs_float64_p": (lp_on.double().exp() - ref.exp()).abs().max().item(),
       "rama_vs_float64_logp": (lp_on.double() - ref).abs().max().item(),
       "logsumexp": lp_on.logsumexp(-1).abs().max().item(),
       "dominancia_min": gan.min().item(), "ganancia_media_nats": gan.mean().item(),
       "futuro": fut,
       "loss_coherente": abs(loss_on + lp_on[:, :-1].gather(-1, y[..., None]).mean().item())}
ok = (res["identidad_apagado"] == 0.0 and res["rama_vs_float64_p"] <= 1e-6 and res["logsumexp"] <= 1e-5
      and res["dominancia_min"] >= -1e-6 and res["futuro"] == 0.0 and res["loss_coherente"] < 1e-5)
print(json.dumps(res, indent=1)); print("TODO_OK" if ok else "FALLO"); shutil.rmtree(tmp)
sys.exit(0 if ok else 1)
