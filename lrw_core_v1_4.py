"""
LRW v1.4 Core Library (Loop-Repel-Write)
========================================
Unified reference implementation combining all verified v1.4 components:
  1. Pillar 1 (Loop): CRRC v7 RadialNorm + Convex-Combined SwiGLU Bounded Loop (NumPy + optional PyTorch).
  2. Pillar 2 (Repel): Token-0-Free Prelude Key extraction (h[1:]) + Hybrid Mode-C cosine-decayed orthogonal repel.
  3. Pillar 3 (Write):
     - Non-Oracle 1st-Order Verified Delta (8 KB/slot) + MajorityTrim Staging (Step-1 45% poison defense).
     - Soft-Blended Nonlinear Delta Atlas (0-Backprop).
     - Pre-lm_head Minimum-L2-Norm Causal 0-GT Dual-Ridge Slot with train-only adaptive Prelude threshold.

Run self-test (CPU, <1s):
  python3 lrw_core_v1_4.py
"""

from __future__ import annotations
import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ==============================================================================
# PILLAR 1: CRRC v7 BOUNDED RECURSION (RadialNorm + Convex SwiGLU)
# ==============================================================================
def radial_norm_np(x: np.ndarray, r_max: float | None = None) -> np.ndarray:
    """Smooth open-ball projection: ||RadialNorm(x)||_2 < r_max without hard clipping."""
    d = x.shape[-1]
    rm = math.sqrt(d) if r_max is None else float(r_max)
    norm_sq = np.sum(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(1.0 + norm_sq / (rm * rm))


if HAS_TORCH:
    class CRRCBoundedLoopCore(nn.Module):
        """
        CRRC v7 Bounded Recursive Loop Core (PyTorch).
        Forward-invariant inside ||h_t||_2 < sqrt(d_loop) for all depth t >= 0.
        Never mutates frozen LLM prefill KV caches; injects via zero-init bridge only.
        """
        def __init__(self, d_loop: int, d_cond: int, d_ff: int | None = None):
            super().__init__()
            self.d_loop = d_loop
            self.r_max = math.sqrt(d_loop)
            d_ff = d_ff or (2 * d_loop)
            self.w_in = nn.Linear(d_loop + d_cond, 2 * d_ff, bias=False)
            self.w_out = nn.Linear(d_ff, d_loop, bias=False)
            self.w_bridge = nn.Linear(d_loop, d_loop, bias=False)
            nn.init.zeros_(self.w_bridge.weight)  # Zero-init bridge for KV-safe LLM coupling

        def radial_norm(self, x: torch.Tensor) -> torch.Tensor:
            norm_sq = (x * x).sum(dim=-1, keepdim=True)
            return x / torch.sqrt(1.0 + norm_sq / (self.r_max * self.r_max))

        def step(self, h_t: torch.Tensor, u_s: torch.Tensor) -> torch.Tensor:
            h_in = self.radial_norm(h_t)
            g_ff, v_ff = self.w_in(torch.cat([h_in, u_s], dim=-1)).chunk(2, dim=-1)
            upd = self.radial_norm(self.w_out(F.silu(g_ff) * v_ff))
            return 0.5 * h_t + 0.5 * upd

        def forward(self, h0: torch.Tensor, u_s: torch.Tensor, n_steps: int) -> torch.Tensor:
            h = self.radial_norm(h0)
            for _ in range(n_steps):
                h = self.step(h, u_s)
            return h0 + self.w_bridge(h)


# ==============================================================================
# PILLAR 2 & 3: TOKEN-0-FREE PRELUDE KEY, MAJORITY-TRIM DELTA & PRE-HEAD SLOT
# ==============================================================================
def extract_prelude_key_np(hidden_seq: np.ndarray) -> np.ndarray:
    """Exclude Token 0 (Attention Sink) via hidden_seq[1:] and L2-normalize."""
    content = hidden_seq[1:] if hidden_seq.shape[0] > 1 else hidden_seq
    mu = content.mean(axis=0)
    return mu / (np.linalg.norm(mu) + 1e-8)


def mode_c_cosine_weight(t: int, window: int = 12) -> float:
    """Hybrid Mode-C cosine decay schedule over t = 0..window-1."""
    if t < 0 or t >= window:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * t / window))


class MajorityTrimDeltaSlot:
    """
    Non-Oracle 1st-Order Verified Delta (8 KB/slot at d=32) + MajorityTrim Staging.
    Defends against Step-1 coherent poisoning up to 45% under unit normalization & p > 0.5.
    """
    def __init__(self, dim: int, lr: float = 0.55, gate_thresh: float = 0.35, stage_buf: int = 72, lam: float = 0.1):
        self.dim = dim
        self.lr = lr
        self.gate_thresh = gate_thresh
        self.stage_buf = stage_buf
        self.lam = lam
        self.W = np.eye(dim, dtype=np.float64)
        self.staged = False
        self._buf_k: list[np.ndarray] = []
        self._buf_v: list[np.ndarray] = []

    @staticmethod
    def _unit(x: np.ndarray) -> np.ndarray:
        return x / (np.linalg.norm(x) + 1e-8)

    def predict(self, k: np.ndarray) -> np.ndarray:
        return self._unit(self.W @ self._unit(k))

    def _run_majority_trim(self) -> None:
        K = np.stack(self._buf_k, axis=0)  # (B, D)
        V = np.stack(self._buf_v, axis=0)  # (B, D)
        idx = np.arange(len(K))
        for keep_frac in (0.75, 0.62, 0.54, 0.52):
            Ki, Vi = K[idx], V[idx]
            W_t = np.linalg.solve(Ki.T @ Ki + self.lam * np.eye(self.dim), Ki.T @ Vi).T
            preds = (W_t @ K.T).T
            preds /= (np.linalg.norm(preds, axis=1, keepdims=True) + 1e-8)
            cos = np.sum(preds * V, axis=1)
            k_keep = max(self.dim + 2, int(len(K) * keep_frac))
            idx = np.argsort(cos)[-k_keep:]
        Ki, Vi = K[idx], V[idx]
        self.W = np.linalg.solve(Ki.T @ Ki + self.lam * np.eye(self.dim), Ki.T @ Vi).T
        self.staged = True
        self._buf_k.clear()
        self._buf_v.clear()

    def update(self, k: np.ndarray, v_obs: np.ndarray) -> bool:
        ku, vu = self._unit(k), self._unit(v_obs)
        if not self.staged:
            self._buf_k.append(ku)
            self._buf_v.append(vu)
            if len(self._buf_k) >= self.stage_buf:
                self._run_majority_trim()
            return False
        pred = self.predict(ku)
        if float(np.dot(pred, vu)) > self.gate_thresh:
            err = vu - (self.W @ ku)
            self.W += self.lr * np.outer(err, ku) / (float(np.dot(ku, ku)) + 1e-6)
            return True
        return False


class PreHeadCausalDeltaSlot:
    """
    LRW v1.4.2 Pre-lm_head Causal 0-GT Dual-Ridge Slot (0-Backprop, 0% KV Corruption).
    Stores minimum-L2-norm causal deltas on the final linear manifold indexed by Token-0-free Prelude Key.
    Initialize with >= 3 prompt phrasings for semantic paraphrase generalization (Regime B).
    """
    def __init__(self, ridge_lam: float = 0.25, min_std_margin: float = 0.005):
        self.ridge_lam = ridge_lam
        self.min_std_margin = min_std_margin
        self.mu: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.adaptive_thresh: float = 1.0

    @staticmethod
    def compute_min_norm_delta(
        w_pass: np.ndarray,
        w_base: np.ndarray,
        logit_pass: float,
        logit_base: float,
        margin: float = 2.5,
    ) -> np.ndarray:
        """Exact closed-form minimum-L2-norm projection onto passing half-space (0-BP, 0-GT)."""
        u = w_pass - w_base
        gap = max(float(logit_base - logit_pass), 0.0)
        denom = float(np.dot(u, u)) + 1e-8
        return ((gap + margin) / denom) * u

    def fit(self, prelude_keys: np.ndarray, delta_hs: np.ndarray) -> dict[str, float]:
        K = np.asarray(prelude_keys, dtype=np.float64)
        dH = np.asarray(delta_hs, dtype=np.float64)
        N = K.shape[0]
        if N < 3:
            raise ValueError("Fail-closed: at least 3 harvested trajectories required.")
        K = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-8)

        self.mu = K.mean(axis=0)
        self.mu /= (np.linalg.norm(self.mu) + 1e-8)
        sims = K @ self.mu
        sim_min, sim_std = float(np.min(sims)), float(np.std(sims))
        self.adaptive_thresh = sim_min - max(3.0 * sim_std, self.min_std_margin)

        G = K @ K.T + self.ridge_lam * np.eye(N)
        A = np.linalg.solve(G, K)
        self.W = dH.T @ A
        return {"adaptive_thresh": self.adaptive_thresh, "train_min": sim_min, "train_std": sim_std}

    def route_and_steer(self, k_pre: np.ndarray) -> tuple[bool, float, np.ndarray | None]:
        assert self.mu is not None and self.W is not None
        ku = k_pre / (np.linalg.norm(k_pre) + 1e-8)
        sim = float(np.dot(ku, self.mu))
        if sim > self.adaptive_thresh:
            return True, sim, self.W @ ku
        return False, sim, None


def _self_test() -> None:
    rng = np.random.default_rng(42)

    # 1) CRRC RadialNorm forward invariance over 100 steps
    d_loop = 64
    r_max = math.sqrt(d_loop)
    h = rng.normal(0, 5.0, size=(d_loop,))
    h = radial_norm_np(h, r_max)
    W_big = rng.normal(0, 2.0, size=(d_loop, d_loop))
    for _ in range(100):
        h = 0.5 * h + 0.5 * radial_norm_np(W_big @ h, r_max)
    assert np.linalg.norm(h) < r_max, "CRRC forward invariance violated!"
    print(f"[PASS] Pillar 1 CRRC Bounded Loop 100-step norm: {np.linalg.norm(h):.3f} < r_max={r_max:.3f}")

    # 2) MajorityTrim Step-1 40% coherent poisoning defense
    d = 24
    Q_true, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Q_adv, _ = np.linalg.qr(rng.normal(size=(d, d)))
    slot = MajorityTrimDeltaSlot(dim=d, stage_buf=72)
    for i in range(200):
        k = rng.normal(size=(d,))
        v = (Q_adv @ k) if (rng.random() < 0.40) else (Q_true @ k)
        slot.update(k, v)
    test_k = rng.normal(size=(100, d))
    cos_vals = [float(np.dot(slot.predict(k), (Q_true @ k) / (np.linalg.norm(Q_true @ k) + 1e-8))) for k in test_k]
    mean_cos = float(np.mean(cos_vals))
    assert mean_cos > 0.90, f"MajorityTrim failed: {mean_cos}"
    print(f"[PASS] Pillar 3 MajorityTrim @ 40% Step-1 Poison: unseen cos = +{mean_cos:.3f}")

    # 3) Pre-Head Causal Delta + Adaptive Prelude Routing (0% FPR)
    proto = rng.normal(size=(64,))
    proto /= np.linalg.norm(proto)
    K_in = np.stack([proto + 0.04 * rng.normal(size=(64,)) for _ in range(15)])
    w_p, w_b = rng.normal(size=(64,)), rng.normal(size=(64,))
    dH_in = np.stack([PreHeadCausalDeltaSlot.compute_min_norm_delta(w_p, w_b, 1.0, 3.0) for _ in range(15)])
    pre_slot = PreHeadCausalDeltaSlot()
    stats = pre_slot.fit(K_in, dH_in)
    ood_k = rng.normal(size=(64,))
    routed_in, sim_in, vec_in = pre_slot.route_and_steer(proto + 0.03 * rng.normal(size=(64,)))
    routed_ood, sim_ood, _ = pre_slot.route_and_steer(ood_k)
    assert routed_in and not routed_ood and vec_in is not None
    assert float(np.dot(w_p - w_b, vec_in)) > 2.0
    print(
        f"[PASS] Pillar 3 Pre-Head Causal Delta: in_cos={sim_in:.4f} (routed), "
        f"ood_cos={sim_ood:.4f} (bypassed), thresh={stats['adaptive_thresh']:.4f}"
    )


if __name__ == "__main__":
    _self_test()
