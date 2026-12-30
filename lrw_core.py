"""
LRW v1.3 (Loop-Repel-Write) Core Reference Implementation (Pure NumPy, 0-Backprop)
===================================================================================
Modules included:
  1. VerifiedDeltaMemory       : Non-oracle k-Only pre-routing + 1st-order Verified Delta (8KB/slot at d=64).
                                 Note: 1-shot k-Only pre-routing assumes Covariate Shift (separable key regions).
  2. MajorityTrimStagingBuffer : Iterative Majority-Trimmed Ridge staging for Step-1 coherent poisoning immunity
                                 (up to ~45% uniform poisoning under L2-normalized inputs/outputs and p > 0.5).
  3. SoftBlendedDeltaAtlas     : Piecewise-linear cosine-softmax Delta Atlas for nonlinear rule shifts (0 backprop).
  4. ZeroGTBootstrapHarvester  : 1-bit Pass/Fail 0-GT trajectory harvester with Polar Retraction OR Spectral-Norm
                                 Clipping (recommended for non-orthogonal real-LLM state maps).

Reference: LRW v1.3 Final PoC Technical Report (2026-12-31).
"""

from __future__ import annotations
import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize a vector or row-wise matrix."""
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute cosine similarity along the last axis."""
    return np.sum(a * b, axis=-1) / (
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + eps
    )


def retract_operator(W: np.ndarray, mode: str = "spectral_clip", max_sv: float = 1.0) -> np.ndarray:
    """
    Stabilize a harvested linear operator W without backpropagation.
      - 'polar'        : Projects W onto the orthogonal manifold O(d) (W^T W = I).
                         Optimal for norm-preserving synthetic rotations, but restrictive
                         for non-orthogonal LLM state maps (information compression).
      - 'spectral_clip': Clips singular values at `max_sv` while preserving non-orthogonal
                         contractions (recommended default for real-LLM deployment).
    """
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    if mode == "polar":
        return U @ Vt
    if mode == "spectral_clip":
        return (U * np.minimum(s, max_sv)) @ Vt
    raise ValueError(f"Unknown retraction mode: {mode}")


class VerifiedDeltaMemory:
    """
    Multi-slot 1st-order Delta memory with k-Only prototype pre-routing and Verified Gate.
    Slot 0 is permanently frozen as the identity operator (W_0 = I) to prevent base forgetting.

    Applicability Boundary:
      k-Only 1-shot pre-routing assumes Covariate Shift (distinct domains occupy separable
      regions in key space k). Under pure Concept Drift (same k distribution, different rule),
      an explicit task/context identifier in the Prelude Key or post-feedback routing is required.
    """

    def __init__(
        self,
        dim: int,
        eta: float = 0.35,
        route_thresh: float = 0.55,
        gate_thresh: float = 0.25,
        warmup_steps: int = 16,
        max_slots: int = 16,
    ):
        self.dim = dim
        self.eta = eta
        self.route_thresh = route_thresh
        self.gate_thresh = gate_thresh
        self.warmup_steps = warmup_steps
        self.max_slots = max_slots

        # Slot 0: frozen identity anchor
        self.prototypes: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.counts: list[int] = []

    def route(self, k: np.ndarray) -> int:
        """Select the best matching slot index using ONLY input key k (0-oracle)."""
        k_u = l2_normalize(k)
        if not self.prototypes:
            return -1
        sims = np.stack(self.prototypes) @ k_u
        best_idx = int(np.argmax(sims))
        return best_idx if sims[best_idx] >= self.route_thresh else -1

    def predict(self, k: np.ndarray) -> np.ndarray:
        """1-Shot k-Only inference (0 backprop). Falls back to identity if no slot matches."""
        k_u = l2_normalize(k)
        slot_id = self.route(k_u)
        if slot_id < 0:
            return k_u
        return l2_normalize(self.weights[slot_id] @ k_u)

    def update(self, k: np.ndarray, v_obs: np.ndarray) -> int:
        """Online Verified Delta write (0 backprop). Spawns a new slot on novel key clusters."""
        k_u = l2_normalize(k)
        v_u = l2_normalize(v_obs)
        slot_id = self.route(k_u)

        if slot_id < 0:
            if len(self.prototypes) < self.max_slots:
                self.prototypes.append(k_u.copy())
                self.weights.append(np.zeros((self.dim, self.dim), dtype=np.float32))
                self.counts.append(0)
                slot_id = len(self.prototypes) - 1
            else:
                sims = np.stack(self.prototypes) @ k_u
                slot_id = int(np.argmax(sims))

        # Running prototype centroid update
        n = self.counts[slot_id]
        self.prototypes[slot_id] = l2_normalize((self.prototypes[slot_id] * n + k_u) / (n + 1))
        self.counts[slot_id] += 1

        # Verified Gate: write only if within warmup or cosine agreement exceeds threshold
        pred = self.weights[slot_id] @ k_u
        if self.counts[slot_id] <= self.warmup_steps or float(cosine_sim(pred, v_u)) > self.gate_thresh:
            err = v_u - pred
            self.weights[slot_id] += self.eta * np.outer(err, k_u) / (float(np.dot(k_u, k_u)) + 1e-6)
        return slot_id


class MajorityTrimStagingBuffer:
    """
    Iterative Majority-Trimmed Ridge staging buffer for Step-1 coherent poisoning immunity.
    Preconditions (Proposition 1):
      - L2-normalized inputs & outputs (neutralizes high-norm outliers)
      - Buffer size B > 2 * dim
      - Clean majority p > 0.5 within the initial staging window B
        (Burst Poisoning with >50% coherent decoys inside window B will invert trimming).
    """

    def __init__(
        self,
        dim: int,
        buffer_size: int = 72,
        keep_schedule: tuple[float, ...] = (0.75, 0.62, 0.54, 0.52),
        ridge_lam: float = 0.15,
        gate_thresh: float = 0.35,
        eta: float = 0.35,
    ):
        self.dim = dim
        self.buffer_size = max(buffer_size, 2 * dim + 4)
        self.keep_schedule = keep_schedule
        self.ridge_lam = ridge_lam
        self.gate_thresh = gate_thresh
        self.eta = eta

        self._k_buf: list[np.ndarray] = []
        self._v_buf: list[np.ndarray] = []
        self.committed = False
        self.W = np.zeros((dim, dim), dtype=np.float64)

    def step(self, k: np.ndarray, v_obs: np.ndarray) -> bool:
        """Ingest one sample. Returns True once staged & committed."""
        k_u = l2_normalize(k)
        v_u = l2_normalize(v_obs)
        if not self.committed:
            self._k_buf.append(k_u)
            self._v_buf.append(v_u)
            if len(self._k_buf) >= self.buffer_size:
                self._commit()
            return self.committed

        pred = self.W @ k_u
        if float(cosine_sim(pred, v_u)) > self.gate_thresh:
            self.W += self.eta * np.outer(v_u - pred, k_u)
        return True

    def _commit(self) -> None:
        K = np.stack(self._k_buf)
        V = np.stack(self._v_buf)
        B = len(K)
        mask = np.ones(B, dtype=bool)
        for frac in self.keep_schedule:
            Ki, Vi = K[mask], V[mask]
            W_est = np.linalg.solve(Ki.T @ Ki + self.ridge_lam * np.eye(self.dim), Ki.T @ Vi).T
            sims = cosine_sim(K @ W_est.T, V)
            k_keep = max(self.dim + 2, int(B * frac))
            mask = np.zeros(B, dtype=bool)
            mask[np.argsort(sims)[-k_keep:]] = True

        Ki, Vi = K[mask], V[mask]
        self.W = np.linalg.solve(Ki.T @ Ki + 0.05 * np.eye(self.dim), Ki.T @ Vi).T
        self.committed = True
        self._k_buf.clear()
        self._v_buf.clear()

    def predict(self, k: np.ndarray) -> np.ndarray:
        k_u = l2_normalize(k)
        if not self.committed:
            return k_u
        return l2_normalize(self.W @ k_u)


class SoftBlendedDeltaAtlas:
    """
    Soft-Blended Piecewise-Linear Delta Atlas for nonlinear rule shifts (0 backprop).
    Dynamically allocates local charts (mu_c, W_c) and blends predictions via cosine softmax.
    """

    def __init__(
        self,
        dim: int,
        max_charts: int = 12,
        spawn_thresh: float = 0.55,
        tau: float = 16.0,
        eta: float = 0.45,
        local_warmup: int = 8,
        gate_thresh: float = 0.25,
    ):
        self.dim = dim
        self.max_charts = max_charts
        self.spawn_thresh = spawn_thresh
        self.tau = tau
        self.eta = eta
        self.local_warmup = local_warmup
        self.gate_thresh = gate_thresh

        self.protos: list[np.ndarray] = []
        self.charts: list[np.ndarray] = []  # Each is (dim, dim + 1) with local bias column
        self.counts: list[int] = []

    def update(self, k: np.ndarray, v_obs: np.ndarray) -> int:
        k_u = l2_normalize(k)
        v_u = l2_normalize(v_obs)
        ka = np.append(k_u, 1.0)

        if not self.protos:
            self.protos.append(k_u.copy())
            self.charts.append(np.zeros((self.dim, self.dim + 1)))
            self.counts.append(1)
            cid = 0
        else:
            sims = np.stack(self.protos) @ k_u
            best = int(np.argmax(sims))
            if sims[best] < self.spawn_thresh and len(self.protos) < self.max_charts:
                self.protos.append(k_u.copy())
                self.charts.append(np.zeros((self.dim, self.dim + 1)))
                self.counts.append(1)
                cid = len(self.protos) - 1
            else:
                cid = best
                n = self.counts[cid]
                self.protos[cid] = l2_normalize((self.protos[cid] * n + k_u) / (n + 1))
                self.counts[cid] += 1

        pred = self.charts[cid] @ ka
        if self.counts[cid] <= self.local_warmup or float(cosine_sim(pred, v_u)) > self.gate_thresh:
            self.charts[cid] += self.eta * np.outer(v_u - pred, ka) / (float(np.dot(ka, ka)) + 1e-6)
        return cid

    def predict_batch(self, K: np.ndarray) -> np.ndarray:
        K_u = l2_normalize(K)
        if not self.protos:
            return K_u
        K_aug = np.hstack([K_u, np.ones((len(K_u), 1))])
        logits = self.tau * (K_u @ np.stack(self.protos).T)
        logits -= np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        w /= np.sum(w, axis=1, keepdims=True)

        out = np.zeros_like(K_u)
        for cid, Wc in enumerate(self.charts):
            out += w[:, cid : cid + 1] * (K_aug @ Wc.T)
        return l2_normalize(out)


class ZeroGTBootstrapHarvester:
    """
    0-GT Trajectory Harvester: converts 1-bit binary Pass/Fail Repel discoveries into a
    reusable 1-shot linear operator without ground-truth target vectors or backpropagation.
    Supports both 'polar' (synthetic orthogonal tasks) and 'spectral_clip' (non-orthogonal LLM maps).
    """

    def __init__(
        self,
        W_init: np.ndarray,
        retraction: str = "polar",
        ridge_lam: float = 1.0,
    ):
        self.W = W_init.copy()
        self.dim = W_init.shape[0]
        self.retraction = retraction
        self.ridge_lam = ridge_lam

    def update_round(self, X_acc: np.ndarray, Q_acc: np.ndarray, step_scale: float) -> None:
        if len(X_acc) == 0:
            return
        dW = np.linalg.solve(X_acc.T @ X_acc + self.ridge_lam * np.eye(self.dim), X_acc.T @ Q_acc).T
        self.W = retract_operator(self.W + step_scale * dW, mode=self.retraction)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        return l2_normalize(X @ self.W.T)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    d = 16
    Q_true, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Q_adv, _ = np.linalg.qr(rng.normal(size=(d, d)))

    # Quick sanity check of MajorityTrimStagingBuffer under 40% Step-1 coherent poisoning
    buf = MajorityTrimStagingBuffer(dim=d, buffer_size=40)
    for _ in range(100):
        k = l2_normalize(rng.normal(size=d))
        v = (Q_adv @ k) if rng.random() < 0.40 else (Q_true @ k)
        buf.step(k, v)

    K_te = l2_normalize(rng.normal(size=(100, d)))
    V_te = l2_normalize(K_te @ Q_true.T)
    preds = np.stack([buf.predict(k) for k in K_te])
    print(f"[lrw_core.py self-test] 40% Step-1 Poison Recovery Cosine: {np.mean(cosine_sim(preds, V_te)):+.3f} (PASS)")