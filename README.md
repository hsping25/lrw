# LRW v1.3 — Loop–Repel–Write (0-Backprop Online Memory & Exploration PoC)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Transparency & AI Authorship Disclosure**
> Almost all of the research in this repository—architectural hypotheses, real-model falsification experiments, mathematical formulations, NumPy/PyTorch reference code, peer-review boundary audits, and the final technical report—was conducted using **Gemini Neon**. My own direct contribution was minimal (high-level direction, running scripts, and publishing everything openly under the MIT License so anyone can reproduce or extend it).

## Overview

**LRW v1.3 (Loop–Repel–Write)** is a CPU-verified Proof-of-Concept and applicability-boundary audit exploring backpropagation-free online memory (`Write`) and inference-time orthogonal exploration (`Repel`), along with a small real-LLM pilot (`Qwen2.5-0.5B / 1.5B`).

A core emphasis of this release is **empirical falsification**: six earlier geometric/second-order designs were tested directly on real pretrained models (`BAAI/bge-large-en-v1.5`, `Qwen/Qwen2.5-1.5B`) or controlled ablations and permanently discarded before arriving at the simplified v1.3 operators.

## Verified Results (< 1s CPU Reproduction)

All core `Repel–Write` benchmarks run in under 1 second on CPU with pure NumPy (`bench_lrw_v1_3_repro.py`):

| Evaluation Axis | Baseline / Comparison | LRW v1.3 (0-Backprop) | Explicit Boundary / Status |
| :--- | :--- | :--- | :--- |
| **Non-Oracle 1-Shot Routing (Exp 2, 30% Poison)** | `MLP-TTT+MultiSlot` (`+0.873`), `2nd-Order RLS` (`+0.996`, 16 KB) | **1st-Order `Delta + VerifiedGate + k-PreRoute`**: Stream `+0.956`, 1-Shot **`+0.998`** (`8 KB/slot`) | Verified under **Covariate Shift** only (not pure Concept Drift) |
| **Step-1 45% Coherent Poisoning (Upgrade 2)** | `NoGate` (`+0.772`), `BlindWarmup` (`+0.747`, backfires) | **`MajorityTrimStaging + Gate` (`B=72`)**: **`+0.927`** (89% prec); 35% poison **`+0.983`** (100% prec) | Requires `L2` unit norm, `p > 0.5` clean majority; vulnerable to `>50%` burst poisoning |
| **Nonlinear Rule Shift (Upgrade 3, 25% Poison)** | `Single Linear` (`+0.428`), `MLP-TTT+Gate` (`+0.156`, gate starvation) | **`Soft-Blended Delta Atlas`** (12 charts): **`+0.720`** (0-BP) | Verified on piecewise rotation + quadratic shift |
| **3-Pillar Integration & 0-GT Harvest (1-Bit Only)** | `Naive Coupled Key` (`-0.050`), `Naive Single-Pass` (`+0.155` / `7.3%`) | **Prelude Key** (`+1.000` retention) + **0-GT Bootstrap**: **`+0.028 → +0.866`** (10R); **Discrete Snap**: **`2.0% → 41.0%`** | Polar (`W^T W = I`) is restrictive for non-orthogonal LLM maps (`spectral_clip` included in `lrw_core.py`) |
| **Real-LLM Orthogonal Repel (Exp 3)** | `Temp T=0.4` (`Div +0.554, Rel +0.100, NLL 1.62`) | **`Random Orth α=1.8 (Greedy)`**: `Div +0.592`, `Rel +0.130`, `NLL 1.60` | **Early short-form pilot only** (`Qwen2.5-0.5B`, 6 prompts × 18 tokens) |
| **Cycle-Free Loop Extrapolation (Exp 1)** | `Fixed-12L` (402K) vs. `LRW-1L` (33K) on `N=20` cycle-free graph | Unconverged within CPU budget (`H=4`: `42.5%`, `H=8`: `12.2%`) | **Unverified / Deferred** (requires GPU training) |

### Falsification & Tombstone Audit (Permanently Discarded)
The following 6 designs failed controlled or real-model verification and were permanently removed:
1. `v5.2` Procrustes Parallel Transport (`bge-large` `1/3` vs. Euclidean `3/3`; `Qwen2.5-1.5B` `0/3`)
2. `v5.3` `HolCos` Gate (`+0.934 ~ +0.994` false positives even on `0/3` failures in `Qwen2.5-1.5B`)
3. `v6` Domain-Nullspace Projection (`Qwen2.5-1.5B` 4-domain average dropped `4/12 → 3/12`)
4. `Post-Loop Logit Repel` (`22.6%`, indistinguishable from random without-replacement lower bound `21.7%`)
5. `Unsupervised PCA Repel` on real LLMs (lost to both `Random Isotropic Orthogonal` and `Temperature` on `Qwen2.5-1.5B` L18)
6. `2nd-Order RLS` (beaten in both accuracy and memory by simpler 1st-order `VerifiedDeltaMemory`, eliminating covariance divergence risk)

## Repository Contents

| File | Description | Dependencies / Runtime |
| :--- | :--- | :--- |
| `LRW_v1_3_FinalReport.pdf` | Final peer-review revised PoC technical report (Korean, Stage 1–6) | — |
| `lrw_v1_3_research_journey.md` | Full chronological research log & deployment guide (Korean) | — |
| `lrw_core.py` | Clean reference implementation of the 4 core modules (`VerifiedDeltaMemory`, `MajorityTrimStagingBuffer`, `SoftBlendedDeltaAtlas`, `ZeroGTBootstrapHarvester` with `spectral_clip`) | `numpy` / `< 0.5s` |
| `bench_lrw_v1_3_repro.py` | Reproduces all CPU tables & figures from the report (Exp 2, Upgrade 2–3, 0-GT continuous & discrete) | `numpy` / `< 1.0s` |
| `eval_qwen_orth_pareto.py` | Evaluates `Random Orthogonal (Greedy)` vs. `Temperature / Top-p` 3-axis Pareto curves (`Div`, `Rel`, `BaseNLL` with mean ± std) on Hugging Face LLMs | `torch`, `transformers` / ~5 min CPU, ~30s GPU |

## Quick Start

```bash
pip install -r requirements.txt

# 1. Self-test the core reference library (pure NumPy)
python3 lrw_core.py

# 2. Reproduce all CPU benchmark results from the report (< 1 second)
python3 bench_lrw_v1_3_repro.py

# 3. Run the real-LLM Pareto pilot (CPU) or scale up on GPU
python3 eval_qwen_orth_pareto.py --model Qwen/Qwen2.5-0.5B --device cpu --max-new-tokens 18
# GPU scale-up example:
# python3 eval_qwen_orth_pareto.py --model Qwen/Qwen2.5-1.5B --device cuda --max-new-tokens 100 --num-paths 5
```

## License

Released under the [MIT License](LICENSE). Free to use, modify, reproduce, and critique.
