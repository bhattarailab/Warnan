import logging
import re
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_MODULE_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_N_DEPTH_BANDS = 4


def _fro_of_product(B: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    Bf, Af = B.float(), A.float()
    return torch.sqrt(((Bf.T @ Bf) * (Af @ Af.T)).sum().clamp_min(0.0))


def _fro_of_delta(B1, A1, B0, A0) -> torch.Tensor:
    return _fro_of_product(torch.cat([B1, -B0], dim=1), torch.cat([A1, A0], dim=0))


class _Site:
    __slots__ = ("name", "layer", "kind", "A", "B", "scaling", "base_fro")

    def __init__(self, name, layer, kind, A, B, scaling, base_fro):
        self.name, self.layer, self.kind = name, layer, kind
        self.A, self.B, self.scaling, self.base_fro = A, B, scaling, base_fro


class LoRAGradientMonitor:
    def __init__(self, model, device, max_grad_norm: float):
        self.device = device
        self.max_grad_norm = float(max_grad_norm)
        self.sites: List[_Site] = []
        self._snapshot: Optional[List] = None

        self._discover(model.module if hasattr(model, "module") else model)
        if not self.sites:
            logger.warning("No LoRA sites found; gradient metrics disabled.")
            return
        torch.cuda.empty_cache()
        self._build_index()

        self._gn_sum = torch.zeros((), device=device)
        self._gn_max = torch.zeros((), device=device)
        self._clip_hits = torch.zeros((), device=device)
        self._gn_count = 0
        logger.info(f"Gradient monitor: {len(self.sites)} LoRA sites, {self.n_layers} layers x {len(self.kinds)} kinds")

    @property
    def enabled(self) -> bool:
        return bool(self.sites)

    @torch.no_grad()
    def _discover(self, model):
        for name, mod in model.named_modules():
            la, lb = getattr(mod, "lora_A", None), getattr(mod, "lora_B", None)
            if la is None or lb is None or not hasattr(la, "keys"):
                continue
            key = next(iter(la.keys()), None)
            if key is None or key not in lb:
                continue
            W0 = getattr(getattr(mod, "base_layer", None), "weight", None)
            if not isinstance(W0, torch.Tensor):
                continue
            m = _LAYER_RE.search(name)
            self.sites.append(_Site(
                name=name,
                layer=int(m.group(1)) if m else -1,
                kind=name.rsplit(".", 1)[-1],
                A=la[key].weight,
                B=lb[key].weight,
                scaling=float(mod.scaling[key]) if hasattr(mod, "scaling") else 1.0,
                base_fro=max(W0.norm(dtype=torch.float32).item(), 1e-12),
            ))

    def _build_index(self):
        self.kinds = [k for k in _MODULE_ORDER if any(s.kind == k for s in self.sites)]
        self.kinds += sorted({s.kind for s in self.sites} - set(self.kinds))
        kind_of = {k: i for i, k in enumerate(self.kinds)}

        layers = sorted({s.layer for s in self.sites if s.layer >= 0}) or [-1]
        row_of = {l: i for i, l in enumerate(layers)}
        self.n_layers = len(layers)
        rows = [row_of.get(s.layer, 0) for s in self.sites]
        ones = torch.ones(len(self.sites), device=self.device)

        self._kind_idx = torch.tensor([kind_of[s.kind] for s in self.sites], device=self.device)
        self._kind_count = torch.zeros(len(self.kinds), device=self.device).index_add_(0, self._kind_idx, ones)

        band = max(1, -(-self.n_layers // _N_DEPTH_BANDS))
        n_band = -(-self.n_layers // band)
        self.band_labels = [
            f"L{i * band:02d}-{min((i + 1) * band, self.n_layers) - 1:02d}" for i in range(n_band)
        ]
        self._band_idx = torch.tensor([r // band for r in rows], device=self.device)
        self._band_count = torch.zeros(n_band, device=self.device).index_add_(0, self._band_idx, ones)

        n_col = len(self.kinds)
        self._grid_shape = (self.n_layers, n_col)
        self._grid_idx = torch.tensor(
            [r * n_col + kind_of[s.kind] for r, s in zip(rows, self.sites)], device=self.device
        )

    def _by_kind(self, values: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(self.kinds), device=self.device).index_add_(0, self._kind_idx, values) / self._kind_count

    def observe_norm(self, total_norm: torch.Tensor) -> None:
        if not self.sites:
            return
        n = total_norm.detach().float()
        self._gn_sum += n
        self._gn_max = torch.maximum(self._gn_max, n)
        self._clip_hits += (n > self.max_grad_norm).float()
        self._gn_count += 1

    def window_stats(self) -> Dict[str, float]:
        if not self.sites or self._gn_count == 0:
            return {}
        gn_sum, gn_max, hits = torch.stack([self._gn_sum, self._gn_max, self._clip_hits]).cpu().tolist()
        n = self._gn_count
        self._gn_sum.zero_()
        self._gn_max.zero_()
        self._clip_hits.zero_()
        self._gn_count = 0
        return {"grad/norm": gn_sum / n, "grad/norm_max": gn_max, "grad/clip_frac": hits / n}

    def grad_stats(self, want_grid: bool = False) -> Dict:
        if not self.sites:
            return {}
        a_g = [s.A.grad for s in self.sites]
        b_g = [s.B.grad for s in self.sites]
        if any(g is None for g in a_g + b_g):
            return {}

        an = torch.stack(torch._foreach_norm(a_g)).float()
        bn = torch.stack(torch._foreach_norm(b_g)).float()
        site = torch.sqrt(an * an + bn * bn)
        n_kind, n_band = len(self.kinds), len(self.band_labels)
        by_band = torch.zeros(n_band, device=self.device).index_add_(0, self._band_idx, site) / self._band_count

        packed = torch.cat([self._by_kind(site), by_band, torch.stack([an.norm(), bn.norm()])]).cpu().tolist()
        ga, gb = packed[n_kind + n_band:]

        out: Dict = {f"grad/mtype/{k}": v for k, v in zip(self.kinds, packed[:n_kind])}
        out.update({f"grad/depth/{b}": v for b, v in zip(self.band_labels, packed[n_kind:n_kind + n_band])})
        out["grad/lora_a_norm"] = ga
        out["grad/lora_b_norm"] = gb
        out["grad/b_over_a"] = gb / ga if ga > 0 else float("nan")

        if want_grid:
            grid = torch.zeros(self._grid_shape[0] * self._grid_shape[1], device=self.device)
            out["_grid"] = grid.index_add_(0, self._grid_idx, site).view(self._grid_shape).cpu().numpy()
        return out

    def snapshot(self) -> None:
        if self.sites:
            self._snapshot = [(s.A.detach().clone(), s.B.detach().clone()) for s in self.sites]

    @torch.no_grad()
    def update_stats(self) -> Dict[str, float]:
        if not self.sites or self._snapshot is None:
            return {}
        snap, self._snapshot = self._snapshot, None
        rel = torch.stack([
            _fro_of_delta(s.B, s.A, B0, A0) * (s.scaling / s.base_fro)
            for s, (A0, B0) in zip(self.sites, snap)
        ])
        del snap
        packed = torch.cat([self._by_kind(rel), torch.stack([rel.mean(), rel.max(), rel.min()])]).cpu().tolist()
        n = len(self.kinds)
        out = {f"update/rel/{k}": v for k, v in zip(self.kinds, packed[:n])}
        out.update({"update/rel_mean": packed[n], "update/rel_max": packed[n + 1], "update/rel_min": packed[n + 2]})
        return out

    @torch.no_grad()
    def drift_stats(self) -> Dict[str, float]:
        if not self.sites:
            return {}
        d = torch.stack([_fro_of_product(s.B, s.A) * (s.scaling / s.base_fro) for s in self.sites])
        packed = torch.cat([self._by_kind(d), torch.stack([d.mean(), d.max()])]).cpu().tolist()
        n = len(self.kinds)
        out = {f"drift/{k}": v for k, v in zip(self.kinds, packed[:n])}
        out.update({"drift/mean": packed[n], "drift/max": packed[n + 1]})
        return out


_VIRIDIS = np.array(
    [
        (68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142),
        (31, 158, 137), (53, 183, 121), (109, 205, 89), (180, 222, 44), (253, 231, 37),
    ],
    dtype=np.float32,
)


def render_grid(grid: np.ndarray, cell_h: int = 9, cell_w: int = 48) -> np.ndarray:
    v = np.log10(np.asarray(grid, dtype=np.float32) + 1e-12)
    lo, hi = float(v.min()), float(v.max())
    x = np.zeros_like(v) if hi - lo < 1e-9 else (v - lo) / (hi - lo)
    t = np.clip(x, 0.0, 1.0) * (len(_VIRIDIS) - 1)
    i0 = np.floor(t).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(_VIRIDIS) - 1)
    f = (t - i0)[..., None]
    rgb = _VIRIDIS[i0] * (1.0 - f) + _VIRIDIS[i1] * f
    return np.repeat(np.repeat(rgb.astype(np.uint8), cell_h, axis=0), cell_w, axis=1)
