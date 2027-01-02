"""E5F: parchea el modeling_llull_mezcla.py de ck_100 de la #329 (Greg3001/minigolfo-llull-v6-s102@1acbd6fe,
Apache-2.0) para aplicar la capa de frases de la #284 (CalvoSeko, #283/#284) en modo fijo sobre su salida.

Uso: python e5f_parche.py MODELING_PUBLICADO FRASES32_PY SALIDA

El módulo publicado queda byte a byte, salvo el aviso de modificación de la §4b de Apache-2.0 tras la línea 2.
Debajo van frases32.py (el mismo de E3, #330) y el bloque de E5F. Sin e5f_frases_slots en config.json (o con 0), el
modelo es exactamente la #329.
"""
import hashlib
import sys
from pathlib import Path

BASE = "9b32d6891c3b051e6fead03f29c4e78be4ca04546a2a02105680469ff6cd6d90"
FRASES = "6fafb939aecc894ea080a4b019fe4ffbf6e26fcd2518a0a0cffc4479ce43c1d4"
src, frases, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
b, f = src.read_bytes(), frases.read_bytes()
assert hashlib.sha256(b).hexdigest() == BASE, "el módulo de partida no es el publicado en la #329"
assert hashlib.sha256(f).hexdigest() == FRASES, "frases32.py no es el de E3"
s = b.decode("utf-8")
l1, l2, resto = s.split("\n", 2)
s = l1 + "\n" + l2 + ("\n# Modificado por Neorichi el 1-ene-2027 (E5F): añade al final frases32 (CalvoSeko, #283/#284) y el "
                      "bloque de E5F. Sin e5f_frases_slots, igual que el original.\n") + resto
s = s.rstrip() + "\n\n\n" + f.decode("utf-8").rstrip() + '''


# =====================================================================================================================
# E5F (Neorichi, 1-ene-2027; prerregistro_e5f.md): la capa de frases de la #284 en modo fijo (ningún parámetro ajustado)
# sobre la salida de llull-v6 (#329, Greg3001), sin tocar nada de la #329: ni pesos, ni rutas, ni la mezcla con ck_075.
# Todo lo anterior a frases32 es el modeling_llull_mezcla.py de la #329 byte a byte (salvo el aviso de la línea 3).
# Un único cambio respecto a E3: las apariciones cuya continuación es un token especial (ids 0 y 1) no cuentan como
# coincidencia, porque la lectura de Marea resta ln 256 a esos ids y las frases no deben devolverles masa.
# Con e5f_frases_slots = 0 (o sin la clave) el modelo es exactamente la #329.
# =====================================================================================================================
def _e5f_lookup(ids, stream, offset, position, slots=96, depth=32):
    # lookup() de la #296 con un único cambio, marcado «E5F»: la continuación se lee antes y filtra las coincidencias.
    b,t=ids.shape
    pad=F.pad(ids,(3,0))
    key=hash4(*(pad[:,i:i+t] for i in range(4))).long()
    first=offset[key].long()
    count=(offset[key+1]-first)
    j=torch.arange(slots,device=ids.device)
    use=count[...,None]>j
    ref=first[...,None]+(count.clamp_min(slots)[...,None]*j)//slots
    end=position[ref.masked_fill(~use,0)].long()
    tokens=stream[end+1].long()
    match=use&(tokens>1)  # E5F: fuera las apariciones cuya continuación es un especial (ids 0 y 1)
    length=torch.zeros_like(end,dtype=torch.int32)
    left=F.pad(ids,(depth,0),value=-1)
    within=end%1001
    for i in range(depth):
        current=left[:,depth-i:depth-i+t,None]
        match=match & (within>=i) & (current!=1) & (stream[(end-i).clamp_min(0)]==current)
        length+=match.int()
    longest=length.amax(-1)
    support=(length==longest[...,None])&(length>=4)
    cnt=support.sum(-1)
    return longest,cnt,support,tokens


def _e5f_fijas(ids, lp, index, slots=96, depth=32):
    # frases32_fijas con _e5f_lookup en lugar de lookup; el resto, idéntico.
    n = len(index["position"])
    f = _e5f_lookup(ids, index["corpus"], index["offset"], index["position"], slots=slots, depth=depth)
    length, cnt, support, tok = f
    freq, history, surprisal = _change(lp, ids, f)
    x = length.float()
    odds = surprisal + cnt.clamp_min(1).log() - math.log(n)
    prior = .44 * odds.clamp(-13, 10) - 4.5 + .27 * (x - 4).clamp_max(15)
    w = prior.sigmoid().clamp_max(.91) * (cnt > 0)
    q = lp.exp() * (1 - w[..., None])
    return q.scatter_add(2, tok, w[..., None] * freq).clamp_min(1.e-35).log()


def _e5f_mezcla(ids, lp, index, slots=96, depth=32):
    # frases32_mezcla con _e5f_fijas: vuelve a prohibir lo que la base prohibía (log-prob < -1e4) y renormaliza.
    prohibido = lp < -1.0e4
    out = _e5f_fijas(ids, lp, index, slots=slots, depth=depth).masked_fill(prohibido, -1.0e9)
    return out - out.logsumexp(dim=-1, keepdim=True)


_E5F_INDICES = {}


def _e5f_indice(model, device):
    # Tablas inmutables, construidas una vez a partir del fichero de entreno fijado (nunca con los tokens de entrada).
    key = str(device)
    if key not in _E5F_INDICES:
        if "cpu" not in _E5F_INDICES:
            tok = Path(getattr(model, "_e5f_raiz", "") or ".") / "tokenizer.json"
            if not tok.is_file():
                raise FileNotFoundError("Usa el directorio local ck_100 con el tokenizer.json oficial")
            tablas = _rebuild_index(INDICE_FILAS, tok)
            if _index_digest(tablas) != INDICE_HUELLA:
                raise ValueError("El índice reconstruido no coincide con el de la #284/#296")
            tablas.pop("invalid_bpe")
            _E5F_INDICES["cpu"] = tablas
        _E5F_INDICES[key] = {k: v.to(device) for k, v in _E5F_INDICES["cpu"].items()}
    return _E5F_INDICES[key]


_E5F_DESDE = LlullMezclaForCausalLM.from_pretrained.__func__
_E5F_FORWARD = LlullMezclaForCausalLM.forward


def _e5f_desde(cls, pretrained_model_name_or_path, *model_args, **kwargs):
    model = _E5F_DESDE(cls, pretrained_model_name_or_path, *model_args, **kwargs)
    model._e5f_raiz = _resolve_dir(str(pretrained_model_name_or_path), kwargs)
    return model


def _e5f_forward(self, input_ids, labels=None, **kwargs):
    slots = int(getattr(self.config, "e5f_frases_slots", 0) or 0)
    if slots <= 0 or self.training:
        return _E5F_FORWARD(self, input_ids, labels=labels, **kwargs)  # exactamente la #329
    lp = _E5F_FORWARD(self, input_ids, **kwargs).logits.float()
    lp = _e5f_mezcla(input_ids, lp, _e5f_indice(self, input_ids.device), slots=slots, depth=32)
    loss = None
    if labels is not None:  # la misma pérdida que la #329
        tgt = labels[:, 1:].reshape(-1)
        pred = lp[:, :-1].reshape(-1, lp.size(-1))
        keep = tgt != -100
        loss = -pred[keep].gather(1, tgt[keep].unsqueeze(1)).mean()
    return CausalLMOutput(loss=loss, logits=lp)


LlullMezclaForCausalLM.from_pretrained = classmethod(_e5f_desde)
LlullMezclaForCausalLM.forward = _e5f_forward
'''
compile(s, "modeling_llull_mezcla.py", "exec")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(s, encoding="utf-8")
print("PARCHE_OK", hashlib.sha256(s.encode()).hexdigest(), "líneas", s.count("\n"))
