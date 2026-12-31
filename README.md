# LRW v1.4.2 — Loop–Repel–Write

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Gates 1–3: ALL-PASS](https://img.shields.io/badge/Real--LLM%200--GT%20Gates%201--3-ALL--PASS-brightgreen.svg)](#2-real-instruct-llm-0-gt-integration--paraphrase-audit-qwen25-15b-instruct-rtx-3060-12gb)

> **TL;DR:** A lightweight, zero-backpropagation framework unifying **Bounded Recursive Depth (Loop)**, **Token-0-Free Orthogonal Activation Steering (Repel)**, and **Zero-Forgetting 0-GT Continual Consolidation (Write)** on frozen LLMs. Verified end-to-end across **A100/L4 GPUs** and **RTX 3060 12GB (`Qwen2.5-1.5B-Instruct`)**: `100.0±0.0%` 7.75× acyclic loop extrapolation, `164.7×` Token-0 attention-sink fix, **`100.0% (30/30)` unseen 1-Shot Greedy Pass@1** (vs. `0.0%` across all 5 baselines & causal controls), **`0/40 (0.0%)` OOD FPR (`ΔPPL = +0.0000`)**, and **`15/15 (100.0%)` unseen paraphrase transfer with `0/6 (0.0%)` keyword-matched Hard-Negative FPR**.

> **Full AI Attribution Disclosure:** Almost all hypotheses, math, code, falsification audits, and reports in this repository were developed using **Gemini Neon**, with independent external GPU audit (A100 40GB / L4 24GB) and Pillar 1–2 breakthroughs contributed by **Joe (`THiiiRD-v1`, Oneiros)**. Human direction, local RTX 3060 12GB verification, and open-sourcing by **Hayden (`hsping25`)**. MIT License.

---

## Key Verified Results

### 1. External GPU Audit (Oneiros, NVIDIA A100 40GB / L4 24GB) — Pillars 1 & 2
| Pillar / Benchmark | Method | Metric 1 | Metric 2 | Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **Pillar 1:** A100 3-Seed Acyclic Extrap. (`H ≤ 4` train) | `Fixed-4L / Fixed-12L` (`134K / 402K`) | `N=20`: `0–5%` | `N=32 (7.75×)`: `0–5%` | OOD collapse |
| **Pillar 1:** A100 3-Seed Acyclic Extrap. (`H ≤ 4` train) | `Naive Residual LRW-1L` (`33.7K`) | `N=20`: `25.4%` | `N=32 (7.75×)`: `37.9%` | Norm-drift collapse |
| **Pillar 1:** A100 3-Seed Acyclic Extrap. (`H ≤ 4` train) | **`CRRC-Bounded LRW` (`33.9K`, +128p)** | **`N=20`: `100.0±0.0%`** | **`N=32 (7.75×)`: `100.0±0.0%`** | **All-seed 100%** |
| **Pillar 2:** `Qwen2.5-1.5B` L18 Long-Form (`80 tok`, `h[1:]`) | `Min-p=0.05` / standard sampling | `Div`: `+0.288` | `BaseNLL`: `1.18–1.20` | Baseline |
| **Pillar 2:** `Qwen2.5-1.5B` L18 Long-Form (`80 tok`, `h[1:]`) | **`Hybrid Mode-C (12-tok, rel=0.35) + T=0.5`** | **`Div`: `+0.296`** | **`BaseNLL`: `0.86`**, `Rep-4`: `6.1%` | **Pareto dominant** |

*Token-0 Sink Forensic Finding:* Excising Token 0 (`h[1:]`, norm `11,586.6` vs. content `70.3`, **`164.7×`**) + mean-centering removed the measurement distortion that previously masked long-form diversity.

### 2. Real Instruct LLM 0-GT Integration & Paraphrase Audit (`Qwen2.5-1.5B-Instruct`, RTX 3060 12GB)
**Architectural Role Decoupling:** Explore at middle layer `L18` (`Hybrid Mode-C + T=0.5`), then bypass 10 nonlinear blocks to write the exact closed-form minimum-$L_2$-norm causal delta directly on the post-RMSNorm, pre-`lm_head` linear manifold—**0 backprop, 0 ground-truth vectors, 0% KV-cache corruption**.

| Phase / Gate | Method & Causal Controls | Pass / Routing | BaseNLL / Cosine | Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 1** (`30 Train`, `K=5`) | `Temp T=0.5` / `Min-p=0.05` (`150` gens each) | `0.0% (0/30)` | — | RLHF lock-in |
| **Gate 1** (`≥40%`, `≥10` harvests) | **`Hybrid Mode-C (rel=0.75) + T=0.5`** | **`83.3% (25/30)`** | `NLL 0.55` (`44` hits) | **PASS** |
| **Phase 2** (`30 Unseen Test`, `T=0`) | `B0 Base` / `B1 T=0.5` / `B2 Temp-Harvest` | `0.0% (0/30)` | — | Total fail |
| **Phase 2** (Causal Controls) | `C1 Random-Dir` (matched norm) / `C2 Opposite (-Δ)` | `0.0% (0/30)` | Causal control | `0.0%` separation |
| **Gate 2** (`+15%p` & beats ctrl) | **`LRW v1.4.2 Pre-Head Dual-Ridge (Greedy)`** | **`100.0% (30/30)`** | **`NLL 0.50`**, `‖Δh̄‖=3.27` | **PASS (`+100%p`)** |
| **Gate 3** (`40 OOD Prompts`) | **Token-0-free Prelude Key (`τ=0.9921`, train-only)** | **`FPR 0/40 (0.0%)`** | **`AUROC 1.000`**, `ΔPPL=+0.0000` | **PASS** |
| **Phase 4** (Paraphrase Audit) | `Regime A` (1 template → 3 unseen paraphrases) | `Routed 0/15` | `τ=0.9926` (`Always-On 100%`) | Over-tight |
| **Phase 4** (`15 Unseen + 6 Hard-Neg`) | **`Regime B` (3 phrasings → 2 unseen paraphrases)** | **`100.0% (15/15)`** | **`Para ≥0.9852` vs `HN ≤0.9621`** | **FPR `0/6`, `0/20`** |

### 3. CPU Continual Core (Exp 2 & Upgrades 2–3, `< 1s`)
- **Exp 2 Alignment:** At `N=400, η=0.55`, 1st-order Delta reaches **`+0.9956`** vs. 2nd-order RLS `+0.9984` (`-0.0028` gap) at **half memory (`8 KB` vs `16 KB`)** and zero covariance divergence risk.
- **Step-1 45% Coherent Poisoning Immunity (`Upgrade 2`):** `MajorityTrim + VerifiedGate` (`B=72`) achieves **`+0.927`** (89% precision) vs. `BlindWarmup` `+0.747` and `NoGate` `+0.772` (subject to `p > 0.5`).
- **Nonlinear Rule Shift (`Upgrade 3`):** Soft-blended `Delta Atlas` (`12` charts, 0-BP) reaches **`+0.720`** vs. `Single Linear` `+0.428` and `Online MLP-TTT+Gate` `+0.156`.

### 4. Falsification & Tombstone Audit (`#1–#7`)
Seven hypotheses were permanently tombstoned by real-model falsification: `(1)` v5.2 Procrustes PT, `(2)` v5.3 HolCos gate, `(3)` v6 Domain-Nullspace, `(4)` Post-Loop Logit Repel, `(5)` LLM Unsup PCA Repel, `(6)` 2nd-order RLS, and **`(7) [NEW]` Single-layer `L18` post-token hidden delta (`h_pass - h_base`) at `t=0`**—on RTX 3060 causal controls, `+v12 (2/6)` lost to both matched-norm `Random (3/6)` and opposite `-v12 (4/6)`.

---

## Repository Structure
```text
lrw/
├── README.md                            # Project overview & verified results
├── LICENSE                              # MIT License
├── requirements.txt                     # Python dependencies
├── lrw_core_v1_4.py                     # Unified v1.4 core library + <1s CPU self-test
├── lrw_live_cli_demo.py                 # Live interactive RTX 3060 playground (Regime B, ~25s harvest)
├── exp_lrw_v1_4_instruct_0gt.py         # Full Stage 2 Qwen2.5-1.5B-Instruct 0-GT + causal controls
├── bench_lrw_v1_3_repro.py              # Full CPU continual-core benchmark (<1s, NumPy)
├── eval_qwen_orth_pareto.py             # Real-LLM orthogonal repel Pareto evaluation
├── reports/
│   ├── LRW_v1_4_FinalReport_EN.pdf      # 4-page Final Technical Report (English)
│   └── LRW_v1_4_FinalReport_KO.pdf      # 4-page Final Technical Report (Korean)
└── docs/
    ├── LRW_v1_4_Research_Journey.md     # Complete v1.0 -> v1.4.2 forensic research chronicle
    └── LRW_v1_4_Interactive_Lab.html    # Zero-install interactive browser simulator (open locally or via GitHub Pages)
```

---

## Quick Start
```bash
pip install -r requirements.txt

# 1) Core library self-test & CPU continual-core benchmark (< 1s, CPU only)
python lrw_core_v1_4.py
python bench_lrw_v1_3_repro.py

# 2) Live Interactive Playground on Qwen2.5-1.5B-Instruct (RTX 3060 / CUDA, ~25s auto-harvest)
python lrw_live_cli_demo.py

# 3) Full 0-GT Gates 1–3 + Causal Controls Reproduction (RTX 3060 / CUDA)
python exp_lrw_v1_4_instruct_0gt.py
```
> **Interactive Browser Lab:** Open `docs/LRW_v1_4_Interactive_Lab.html` directly in any browser (or enable GitHub Pages on `/docs`) to interactively explore Pillar 1 bounded recursion, Step-1 45% poisoning dynamics, and Regime A vs. Regime B paraphrase routing.

---

## Honest Scope & Future Work
- **Current scope:** Real-LLM 0-GT transfer is explicitly scoped to opening decision-boundary (`t=0`) behavioral overrides and Covariate-Shift routing.
- **Next steps:** (1) Multi-position 0-BP writing for mid-sequence (`t ≥ 15`) constraint violations, (2) post-hoc feedback routing for pure Concept Drift under identical prompts, and (3) scaling to 7B+ models with executable code and math verifiers.

---

## Related Project
- **CRRC (Cache-Resident Recursive Co-Processor):** https://github.com/hsping25/crrc
