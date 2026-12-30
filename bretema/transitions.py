"""Memoria discreta actualizada en el orden de los lotes de entrenamiento."""
import numpy as np
import torch

from .modeling_bretema import ORDERS, suffix_keys


class TransitionBank:
    def __init__(self, bits):
        self.bits = bits
        self.table = torch.zeros(len(ORDERS), 1 << bits, dtype=torch.int32)

    @torch.no_grad()
    def update(self, rows):
        # Solo CPU. Cada lote se consulta con los parámetros del paso anterior.
        ids = torch.as_tensor(rows.astype(np.int64, copy=False))
        target = ids[:, 1:].numpy()
        for i, (address, tag, valid) in enumerate(suffix_keys(ids[:, :-1], self.bits)):
            keep = valid.numpy()
            index = address.numpy()[keep]
            slot = self.table[i].numpy()
            code = ((tag.numpy()[keep] << 16) | target[keep]).astype(np.int32)
            repeat = (slot[index] & np.int32(-32769)) == code
            # np.put recorre los índices en orden, gana el último del lote.
            np.put(slot, index, code | (repeat.astype(np.int32) << 15))
