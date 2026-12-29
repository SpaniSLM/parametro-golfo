"""Optimizadores para Cauce: Muon (NS-5) y SOAP (eigenbase QR) con AdamW auxiliar.

Atribuciones:
- Cauce y Optim (Muon): EduardGilM / parametro-golfo (Apache-2.0) y Keller Jordan et al. (Muon).
- SoapOptim (SOAP): Vyas et al., ICLR 2025, arXiv:2409.11321 ("SOAP: Improving and Stabilizing
  Shampoo using Adam"), adaptado de experimentos/exp02_optimizadores/optimizers.py (EXP-02).
"""
import torch

NS = 5


def _adam_groups(model, libre, lexico):
    """Separa los parámetros no-2D / auxiliares (embeddings, copia, router, escalas) para AdamW."""
    adam = {}
    matrix_params = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and not name.endswith("router.weight") and name.startswith(("layers.", "read.")):
            matrix_params.append((name, p))
        else:
            emb, head = (.007, .0014) if lexico else (.01, .002) if libre else (.0025, .0015)
            lr = .008 if p.ndim != 2 else emb if name == "tokens.weight" else head
            rates = (.006, .08) if name == "pairs.weight" else (lr, .1 if p.ndim == 2 else 0.)
            adam.setdefault(rates, []).append(p)
    groups = [dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()]
    return matrix_params, groups


class Optim:
    def __init__(self, model, batch=100):
        self.libre = not model.config.tie_word_embeddings
        self.lexico = bool(model.config.pairs)
        matrix_params, adam_groups = _adam_groups(model, self.libre, self.lexico)
        self.groups = {}
        for _, p in matrix_params:
            self.groups.setdefault(tuple(p.shape), []).append(p)
        self.adam = torch.optim.AdamW(adam_groups,
                                      betas=(.9, .96**(batch/100)), fused=next(model.parameters()).is_cuda)
        self.buffers = [ps[0].new_zeros(len(ps), *shape) for shape, ps in self.groups.items()]

    def flops(self):
        # Por iteración se calcula XXᵀ, su cuadrado y otro producto por X.
        return 2*NS*sum(len(g)*min(m, n)**2*(2*max(m, n) + min(m, n)) for (m, n), g in self.groups.items())

    def total_flops(self, steps):
        return self.flops() * steps

    def state_dict(self):
        return dict(adam=self.adam.state_dict(), muon=self.buffers)

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for dst, src in zip(self.buffers, state["muon"], strict=True):
            dst.copy_(src)

    @torch.no_grad()
    def step(self, i, steps):
        warm, ramp = (60, 2000) if self.libre else (100, 3000)
        if self.lexico:
            warm, ramp = 30, 1000
        scale = min((i+1)/warm, 1., .03 + .97*(1-i/(steps-1))/.45)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()
        beta, lr = min(.95, .85 + i/ramp), (.010 if self.lexico else .014) * scale
        for buf, ((m, n), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1-beta)
            grad.lerp_(buf, beta)
            x = grad / (grad.norm(dim=(-2, -1), keepdim=True) + 1e-7)
            if x.is_cuda:
                x = x.bfloat16()
            if m > n:
                x = x.mT
            for _ in range(NS):
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
                x = torch.baddbmm(x, b, x, beta=3.4445)
            update = (x.mT if m > n else x).float()
            torch._foreach_mul_(ps, 1 - .02*lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-lr*max(1., (m/n)**.5))
        return lr


class SoapOptim:
    """SOAP (Vyas et al., arXiv:2409.11321) agrupado por forma 3D + AdamW auxiliar de Cauce.

    Sustituye Muon (NS-5) sobre las matrices 2D (`layers.*`, `read.*`, excluyendo `router.weight`),
    aplicando Split QKV (`3d x d -> 3 x (d, d)`) y agrupando matrices de igual forma en tensores
    3D `(B, m, n)` para máxima eficiencia en GPU y contabilidad exacta de FLOPs.
    """

    def __init__(
        self,
        model,
        batch=25,
        *,
        lr=None,
        betas=None,
        shampoo_beta=None,
        eps=1e-8,
        weight_decay=0.05,
        precondition_frequency=25,
        max_precond_dim=1024,
        split_qkv=True,
        cautious_wd=False,
        warm=None,
    ):
        self.libre = not model.config.tie_word_embeddings
        self.lexico = bool(model.config.pairs)
        self.batch = batch
        # Calibración por tamaño de lote: a batch=25 (20k pasos) preserva el horizonte en tokens
        # de EXP-02 (batch=128, beta2=0.95 -> 0.95**(25/128) ≈ 0.990) y usa lr=2.2e-3 validado en calibración.
        self.lr_peak = lr if lr is not None else (.0022 if self.lexico else .0020 if self.libre else .0020)
        b2_default = round(0.95 ** (batch / 128), 6)
        self.betas = betas if betas is not None else (0.95, b2_default)
        self.shampoo_beta = shampoo_beta if shampoo_beta is not None else b2_default
        self.eps = eps
        self.weight_decay = weight_decay
        self.precondition_frequency = precondition_frequency
        self.max_precond_dim = max_precond_dim
        self.split_qkv = split_qkv
        self.cautious_wd = cautious_wd
        self.warm = warm if warm is not None else 60

        matrix_params, adam_groups = _adam_groups(model, self.libre, self.lexico)
        self.adam = torch.optim.AdamW(adam_groups,
                                      betas=(.9, .96**(batch/100)), fused=next(model.parameters()).is_cuda)

        # Agrupa matrices por forma efectiva (m_eff, n_eff) tras Split QKV
        self.groups = {}
        for name, p in matrix_params:
            chunks = 3 if (split_qkv and name.endswith(".qkv.weight") and p.size(0) == 3 * p.size(1)) else 1
            shape = (p.size(0) // chunks, p.size(1))
            self.groups.setdefault(shape, []).append((p, chunks))

        self.step_count = 0
        self.states = {}

    def _init_group_state(self, shape, items):
        m, n = shape
        total_chunks = sum(c for _, c in items)
        device = items[0][0].device
        use_l = m <= self.max_precond_dim
        use_r = n <= self.max_precond_dim
        return {
            "use_l": use_l,
            "use_r": use_r,
            "exp_avg": torch.zeros((total_chunks, m, n), device=device, dtype=torch.float32),
            "exp_avg_sq": torch.zeros((total_chunks, m, n), device=device, dtype=torch.float32),
            "L": torch.zeros((total_chunks, m, m), device=device, dtype=torch.float32) if use_l else None,
            "R": torch.zeros((total_chunks, n, n), device=device, dtype=torch.float32) if use_r else None,
            "Q_L": None,
            "Q_R": None,
        }

    @staticmethod
    def _project(x, q_l, q_r):
        if q_l is not None:
            x = q_l.mT @ x
        if q_r is not None:
            x = x @ q_r
        return x

    @staticmethod
    def _project_back(x, q_l, q_r):
        if q_l is not None:
            x = q_l @ x
        if q_r is not None:
            x = x @ q_r.mT
        return x

    @staticmethod
    def _init_eigenbasis(mat):
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        _, q = torch.linalg.eigh(sym)
        return q.flip(-1).contiguous()

    @staticmethod
    def _update_eigenbasis_qr(mat, q_prev, exp_avg_sq, dim_axis):
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        # Reutiliza sq = sym @ q_prev tanto para el cociente de Rayleigh como para y = sym @ q_sorted
        sq = sym @ q_prev
        rayleigh = (q_prev * sq).sum(dim=-2)
        order = torch.argsort(rayleigh, dim=-1, descending=True)

        idx_q = order.unsqueeze(-2).expand_as(sq)
        y = torch.gather(sq, -1, idx_q)
        if dim_axis == -2:
            idx_v = order.unsqueeze(-1).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -2, idx_v)
        else:
            idx_v = order.unsqueeze(-2).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -1, idx_v)

        q_new, r = torch.linalg.qr(y)
        signs = torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        q_new = q_new * signs.unsqueeze(-2)
        return q_new.contiguous(), exp_avg_sq.contiguous()

    def total_flops(self, steps):
        """FLOPs exactos (conservadores) de SOAP durante `steps` pasos.

        Por cada bloque `(m, n)` y cada lado precondicionado (`d <= max_precond_dim`):
        - Por paso: 4 productos matriciales (`G@Gᵀ`, `Qᵀ@G`, `Qᵀ@M`, `Q@U`) = `8 * d^2 * otro`.
        - En paso 1: descomposición `eigh(d x d)` acotada conservadoramente en `10 * d^3`.
        - Cada `precondition_frequency` pasos: `sym @ q_prev` (`2 * d^3`) + Householder QR (`4 * d^3`) = `6 * d^3`.
        """
        n_qr = steps // self.precondition_frequency
        per_step = 0
        per_qr = 0
        init_eigh = 0
        for (m, n), items in self.groups.items():
            cnt = sum(c for _, c in items)
            if m <= self.max_precond_dim:
                per_step += cnt * 8 * (m * m * n)
                per_qr += cnt * 6 * (m ** 3)
                init_eigh += cnt * 10 * (m ** 3)
            if n <= self.max_precond_dim:
                per_step += cnt * 8 * (m * n * n)
                per_qr += cnt * 6 * (n ** 3)
                init_eigh += cnt * 10 * (n ** 3)
        return per_step * steps + per_qr * n_qr + init_eigh

    def flops(self):
        """FLOPs por paso sin amortizar QR (usar `total_flops(steps)` para el presupuesto total)."""
        per_step = 0
        for (m, n), items in self.groups.items():
            cnt = sum(c for _, c in items)
            if m <= self.max_precond_dim:
                per_step += cnt * 8 * (m * m * n)
            if n <= self.max_precond_dim:
                per_step += cnt * 8 * (m * n * n)
        return per_step

    def state_dict(self):
        return dict(
            adam=self.adam.state_dict(),
            step_count=self.step_count,
            states={shape: dict(st) for shape, st in self.states.items()},
        )

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        self.step_count = state["step_count"]
        self.states = {}
        for shape, saved_st in state["states"].items():
            items = self.groups[shape]
            device = items[0][0].device
            self.states[shape] = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in saved_st.items()
            }

    @torch.no_grad()
    def step(self, i, steps):
        warm_adam = 30 if self.lexico else (60 if self.libre else 100)
        decay = .03 + .97 * (1 - i / max(steps - 1, 1)) / .45
        scale_adam = min((i + 1) / warm_adam, 1., decay)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale_adam
        self.adam.step()

        scale_soap = min((i + 1) / self.warm, 1., decay)
        lr = self.lr_peak * scale_soap
        b1, b2 = self.betas
        self.step_count += 1
        step_t = self.step_count
        # Media acumulada exacta al inicio hasta alcanzar shampoo_beta (evita sesgo del paso 1)
        b_sh_eff = min(self.shampoo_beta, 1.0 - 1.0 / step_t)
        bc1 = 1.0 - b1 ** step_t
        bc2 = 1.0 - b2 ** step_t
        do_qr = step_t > 1 and (step_t % self.precondition_frequency == 0)

        for shape, items in self.groups.items():
            m, n = shape
            st = self.states.get(shape)
            if st is None:
                st = self._init_group_state(shape, items)
                self.states[shape] = st

            g_3d = torch.cat([p.grad.float().view(chunks, m, n) for p, chunks in items], dim=0)

            if st["use_l"]:
                gg_l = g_3d @ g_3d.mT
                st["L"].lerp_(gg_l, 1.0 - b_sh_eff)
            if st["use_r"]:
                gg_r = g_3d.mT @ g_3d
                st["R"].lerp_(gg_r, 1.0 - b_sh_eff)

            if step_t == 1:
                if st["use_l"]:
                    st["Q_L"] = self._init_eigenbasis(st["L"])
                if st["use_r"]:
                    st["Q_R"] = self._init_eigenbasis(st["R"])
            elif do_qr:
                if st["use_l"]:
                    st["Q_L"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                        st["L"], st["Q_L"], st["exp_avg_sq"], dim_axis=-2
                    )
                if st["use_r"]:
                    st["Q_R"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                        st["R"], st["Q_R"], st["exp_avg_sq"], dim_axis=-1
                    )

            q_l, q_r = st["Q_L"], st["Q_R"]
            st["exp_avg"].lerp_(g_3d, 1.0 - b1)
            g_rot = self._project(g_3d, q_l, q_r)
            st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)

            m_rot = self._project(st["exp_avg"], q_l, q_r)
            u_rot = (m_rot / bc1) / ((st["exp_avg_sq"] / bc2).sqrt() + self.eps)
            upd = self._project_back(u_rot, q_l, q_r)

            sizes = [chunks for _, chunks in items]
            ps = [p for p, _ in items]
            upds = [u.view_as(p).to(dtype=p.dtype) for p, u in zip(ps, upd.split(sizes, dim=0), strict=True)]
            if self.weight_decay > 0.0:
                if self.cautious_wd:
                    for p, u in zip(ps, upds, strict=True):
                        mask = (u * p) >= 0
                        p.addcmul_(p, mask.to(p.dtype), value=-lr * self.weight_decay)
                else:
                    torch._foreach_mul_(ps, 1.0 - lr * self.weight_decay)
            torch._foreach_add_(ps, upds, alpha=-lr)
        return lr
