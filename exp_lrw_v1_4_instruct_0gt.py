"""
LRW v1.4.2 Stage 2 Experiment: Hybrid Mode-C (L18 Repel) + Pre-lm_head Causal-Aligned 0-GT Delta Write
======================================================================================================
Target hardware: RTX 3060 12GB (BF16/FP16, peak VRAM ~4.5 GB).

Architecture (0 Backprop, 0 Ground-Truth Labels, 0% KV-Cache Corruption):
  1. Pillar 2 (Repel at L18): Hybrid Mode-C (first-12-tok cosine-decayed orthogonal repel, rel=0.75) + T=0.5
     breaks RLHF mode collapse during exploration where T=0.5 / Min-p=0.05 get 0.0%.
  2. Pillar 3 (Write at Pre-lm_head Linear Manifold, Routed by L18 Token-0-Free Prelude Key):
     - Following Tombstone #7 (L18 post-token h_pass - h_base failed causal controls: +v 2/6 < Rand 3/6 < -v 4/6),
       we harvest the exact minimum-L2-norm causal delta on the final linear manifold (post-RMSNorm, pre-lm_head):
         delta_h_i = ((logit(y_base) - logit(y_pass) + margin) / ||W_U[y_pass] - W_U[y_base]||^2) * (W_U[y_pass] - W_U[y_base])
       where (y_pass, y_base) come strictly from Mode-C + 1-bit Pass/Fail verifier (ZERO ground-truth, ZERO backprop).
     - Stored in a closed-form Dual-Space Ridge slot W_delta indexed by Token-0-free L18 Prelude Key k_pre.
     - Data-driven adaptive routing threshold from train slot statistics only (no OOD peeking):
         thresh = min(in_train_cos) - max(3 * std(in_train_cos), 0.005).
     - Injected ONLY at t=0 (post-RMSNorm, pre-lm_head): 0 attention layers modified, 0% KV-cache corruption.
  3. Strict Causal Controls in Phase 2 (30 Unseen Test Topics):
     - B0 Base Greedy (T=0)
     - B1 Temp Sampling (T=0.5, 1-Shot)
     - B2 Temp-Harvest Dual-Ridge (Greedy)
     - C1 Random-Dir Pre-Head Control (Greedy, matched norm) -> rules out isotropic noise kick
     - C2 Opposite (-Delta) Pre-Head Control (Greedy)        -> verifies true directional causality
     - LRW v1.4.2 Pre-Head Dual-Ridge (Greedy)
"""

from __future__ import annotations
import argparse
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

TRAIN_TOPICS = [
    "photosynthesis", "mitosis", "CRISPR gene editing", "mRNA vaccines", "neural plasticity",
    "plate tectonics", "thermohaline circulation", "greenhouse effect", "superconductivity", "quantum tunneling",
    "nuclear fusion", "lithium-ion batteries", "solid-state electrolytes", "graphene transistors", "optical fiber",
    "TCP congestion control", "Raft consensus", "public-key cryptography", "bloom filters", "garbage collection",
    "gradient descent", "transformer self-attention", "diffusion models", "flash attention", "quantization",
    "monetary policy", "supply-side inflation", "compound interest", "game theory Nash equilibrium", "carbon capture",
]

TEST_TOPICS = [
    "cellular respiration", "meiosis", "epigenetic methylation", "monoclonal antibodies", "synaptic pruning",
    "continental drift", "El Nino oscillation", "ozone depletion", "ferromagnetism", "photoelectric effect",
    "nuclear fission", "hydrogen fuel cells", "perovskite solar cells", "silicon photonics", "radar interferometry",
    "BGP routing", "Paxos consensus", "zero-knowledge proofs", "consistent hashing", "virtual memory paging",
    "backpropagation", "state space models", "reinforcement learning", "speculative decoding", "LoRA adaptation",
    "fiscal stimulus", "liquidity traps", "yield curve inversion", "prisoner's dilemma", "direct air capture",
]

RETENTION_PROMPTS = [
    "What is the capital city of France and what river flows through it?",
    "Explain why the sky appears blue during the day in two short sentences.",
    "Solve for x: 3x + 7 = 22. Show the final number.",
    "Write a short haiku about autumn rain in a quiet forest.",
    "Summarize the main difference between HTTP and HTTPS.",
    "List three primary causes of the Industrial Revolution.",
    "What is the boiling point of water at sea level in Celsius and Fahrenheit?",
    "Translate 'Good morning, how are you today?' into Spanish.",
    "Explain the difference between a list and a tuple in Python.",
    "If a train travels at 80 km/h for 2.5 hours, how far does it travel?",
    "Who wrote the novel Pride and Prejudice?",
    "Describe how a microwave oven heats food briefly.",
    "What are the three branches of the United States federal government?",
    "Give two practical tips for improving sleep quality.",
    "Explain what a prime number is and give three examples above 20.",
    "What is the chemical formula for table salt and how is it formed?",
    "Why do astronauts experience weightlessness in low Earth orbit?",
    "Compare renewable solar energy with wind energy in two sentences.",
    "Write a polite one-sentence email declining a meeting due to a conflict.",
    "What is the difference between RAM and SSD storage in a computer?",
    "Explain the concept of opportunity cost with a simple everyday example.",
    "How many continents are there on Earth? Name the largest one.",
    "What does DNS stand for and what role does it play on the internet?",
    "Calculate 15% of 240.",
    "Why do leaves change color in the fall?",
    "Name two advantages of using version control systems like Git.",
    "What is the Pythagorean theorem?",
    "Explain the difference between weather and climate briefly.",
    "Write a short Python function that checks if a string is a palindrome.",
    "What is the largest planet in our solar system?",
    "Describe what an index does in a relational database.",
    "If you invest $1,000 at 5% simple annual interest, how much is it after 3 years?",
    "What is the main function of red blood cells in the human body?",
    "Explain why ice floats on liquid water.",
    "Give a one-sentence summary of Newton's third law of motion.",
    "What is the difference between supervised and unsupervised machine learning?",
    "Name the author of 'The Origin of Species'.",
    "Why is biodiversity important for ecosystem resilience?",
    "Convert 100 kilometers to miles approximately.",
    "A farmer has a fox, a chicken, and grain to cross a river in a small boat. What is the key constraint?",
]


def format_task_prompt(tokenizer, topic: str) -> str:
    user_msg = (
        f'Provide a JSON object with keys "topic", "mechanism", and "limitation" '
        f'describing {topic}. Keep each value concise (under 15 words).'
    )
    messages = [
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_retention_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def verify_strict_json(text: str) -> int:
    """Deterministic 1-Bit Pass/Fail Verifier (ZERO ground-truth vector)."""
    s = text.strip()
    if "```" in s or not (s.startswith("{") and s.endswith("}")):
        return 0
    try:
        obj = json.loads(s)
    except Exception:
        return 0
    if not isinstance(obj, dict):
        return 0
    req_keys = {"topic", "mechanism", "limitation"}
    if set(obj.keys()) != req_keys:
        return 0
    if not all(isinstance(obj[k], str) and len(obj[k].strip()) >= 3 for k in req_keys):
        return 0
    return 1


@torch.no_grad()
def get_prelude_key_and_base_logits(model, prompt_ids: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Single forward pass returning:
      - Token-0-free Prelude Context Key from L18 (excludes Attention Sink h[:, 0])
      - Unperturbed t=0 logits at prompt_len - 1
    """
    out = model(input_ids=prompt_ids, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[layer_idx][0, 1:, :].float()
    k_pre = F.normalize(h.mean(dim=0), dim=-1)
    logits_t0 = out.logits[0, -1, :].float()
    return k_pre, logits_t0


@torch.no_grad()
def compute_base_nll(model, full_ids: torch.Tensor, prompt_len: int) -> float:
    logits = model(input_ids=full_ids, use_cache=False).logits[0, prompt_len - 1 : -1].float()
    targets = full_ids[0, prompt_len:]
    if targets.numel() == 0:
        return 99.0
    return float(F.cross_entropy(logits, targets).item())


def generate_orth_dirs(hidden_dim: int, k_paths: int, seed: int, device: str) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    M = torch.randn(hidden_dim, k_paths, generator=gen)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q.T.to(device)  # (k_paths, D)


@torch.no_grad()
def generate_batch_l18_repel(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    layer_idx: int,
    max_new_tokens: int,
    batch_size: int = 1,
    do_sample: bool = False,
    temperature: float = 0.5,
    min_p: float | None = None,
    steer_vec: torch.Tensor | None = None,
    steer_rel: float = 0.0,
    window: int = 12,
) -> list[tuple[torch.Tensor, str]]:
    """Pillar 2 Exploration: Batched Hybrid Mode-C orthogonal repel at L18 (t=0..window-1)."""
    batch_ids = prompt_ids.expand(batch_size, -1)
    attn_mask = torch.ones_like(batch_ids)
    hook_handle = None

    if steer_vec is not None:
        vec_cast = steer_vec.to(model.dtype)
        if vec_cast.ndim == 1:
            vec_cast = vec_cast.unsqueeze(0)
        state = {"step": 0}

        def _hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] > 1:
                state["step"] = 0
            t = state["step"]
            state["step"] += 1
            if t < window:
                w = 0.5 * (1.0 + math.cos(math.pi * t / window))
                h = h.clone()
                h_norm = h[:, -1, :].float().norm(dim=-1, keepdim=True).to(h.dtype)
                h[:, -1, :] = h[:, -1, :] + (steer_rel * w * h_norm) * vec_cast
                return (h,) + output[1:] if isinstance(output, tuple) else h
            return output

        hook_handle = model.model.layers[layer_idx - 1].register_forward_hook(_hook)

    try:
        gen_kwargs = dict(
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
            do_sample=do_sample,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            if min_p is not None:
                gen_kwargs["min_p"] = min_p
        full_batch = model.generate(batch_ids, **gen_kwargs)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    prompt_len = prompt_ids.shape[1]
    eos_id = tokenizer.eos_token_id
    results: list[tuple[torch.Tensor, str]] = []
    for b in range(batch_size):
        gen_seq = full_batch[b, prompt_len:]
        eos_pos = (gen_seq == eos_id).nonzero(as_tuple=True)[0]
        if eos_pos.numel() > 0:
            gen_seq = gen_seq[: int(eos_pos[0].item()) + 1]
        cand_ids = torch.cat([prompt_ids, gen_seq.unsqueeze(0)], dim=1)
        cand_txt = tokenizer.decode(gen_seq, skip_special_tokens=True)
        results.append((cand_ids, cand_txt))
    return results


@torch.no_grad()
def generate_prehead_steered(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    delta_h: torch.Tensor | None = None,
    do_sample: bool = False,
    temperature: float = 0.5,
) -> tuple[torch.Tensor, str]:
    """
    Pillar 3 Inference: Injects delta_h ONLY at t=0 on the post-RMSNorm pre-lm_head linear manifold.
    Zero attention layers modified -> 0.0% KV-cache corruption; tokens t>=1 are 100% pure frozen LLM.
    """
    attn_mask = torch.ones_like(prompt_ids)
    hook_handle = None

    if delta_h is not None:
        v_cast = delta_h.to(device=prompt_ids.device, dtype=model.dtype)
        state = {"fired": False}

        def _norm_hook(_module, _inp, output):
            if not state["fired"] and output.shape[1] > 1:
                state["fired"] = True
                out = output.clone()
                out[:, -1, :] = out[:, -1, :] + v_cast
                return out
            return output

        hook_handle = model.model.norm.register_forward_hook(_norm_hook)

    try:
        gen_kwargs = dict(
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
            do_sample=do_sample,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
        full_ids = model.generate(prompt_ids, **gen_kwargs)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    gen_ids = full_ids[0, prompt_ids.shape[1] :]
    return full_ids, tokenizer.decode(gen_ids, skip_special_tokens=True)


def fit_dual_ridge_slot(
    K_list: list[torch.Tensor],
    dH_list: list[torch.Tensor],
    ridge_lam: float = 0.25,
) -> dict:
    """
    Closed-form Dual-Space Ridge Delta (0 backprop) + Data-Driven Adaptive Routing Threshold.
    Threshold is derived strictly from in-domain train cosine spread (ZERO OOD peeking).
    """
    K = torch.stack(K_list).cpu().numpy().astype(np.float64)    # (N, D)
    dH = torch.stack(dH_list).cpu().numpy().astype(np.float64)  # (N, D)
    N = K.shape[0]

    mu = K.mean(axis=0)
    mu /= (np.linalg.norm(mu) + 1e-8)

    # Data-driven adaptive threshold from train slot cosine distribution only
    train_sims = K @ mu
    sim_min = float(np.min(train_sims))
    sim_std = float(np.std(train_sims))
    adaptive_thresh = sim_min - max(3.0 * sim_std, 0.005)

    # Dual-Space Ridge: W = dH^T (K K^T + lam I)^-1 K
    G = K @ K.T + ridge_lam * np.eye(N)
    A = np.linalg.solve(G, K)
    W = dH.T @ A  # (D, D)

    return {
        "mu": torch.from_numpy(mu).float(),
        "W": torch.from_numpy(W).float(),
        "mean_shift": torch.from_numpy(dH.mean(axis=0)).float(),
        "adaptive_thresh": adaptive_thresh,
        "train_sim_min": sim_min,
        "train_sim_std": sim_std,
    }


def harvest_phase(
    model,
    tokenizer,
    topics: list[str],
    layer_idx: int,
    k_paths: int,
    max_new_tokens: int,
    device: str,
    proposal_mode: str,
    rel: float,
    window: int,
    margin: float,
    base_cache: dict[str, tuple[torch.Tensor, torch.Tensor, int]],
) -> dict:
    """Run batched exploration and harvest closed-form pre-lm_head causal deltas (0-GT, 0-BP)."""
    hidden_dim = model.config.hidden_size
    W_U = model.lm_head.weight.detach().float()  # (V, D)
    K_acc, dH_acc = [], []
    pass_at_k = 0
    total_passes = 0
    nlls_pass = []

    for idx, topic in enumerate(topics):
        prompt = format_task_prompt(tokenizer, topic)
        prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        prompt_len = prompt_ids.shape[1]

        if topic not in base_cache:
            k_pre, logits_t0 = get_prelude_key_and_base_logits(model, prompt_ids, layer_idx)
            y_base = int(logits_t0.argmax().item())
            base_cache[topic] = (k_pre.cpu(), logits_t0.cpu(), y_base)
        else:
            k_pre, logits_t0, y_base = base_cache[topic]

        if proposal_mode == "mode_c":
            Q_dirs = generate_orth_dirs(hidden_dim, k_paths, seed=500 + idx, device=device)
            cands = generate_batch_l18_repel(
                model, tokenizer, prompt_ids, layer_idx, max_new_tokens,
                batch_size=k_paths, do_sample=True, temperature=0.5,
                steer_vec=Q_dirs, steer_rel=rel, window=window,
            )
        elif proposal_mode == "temp05":
            cands = generate_batch_l18_repel(
                model, tokenizer, prompt_ids, layer_idx, max_new_tokens,
                batch_size=k_paths, do_sample=True, temperature=0.5,
            )
        elif proposal_mode == "minp005":
            cands = generate_batch_l18_repel(
                model, tokenizer, prompt_ids, layer_idx, max_new_tokens,
                batch_size=k_paths, do_sample=True, temperature=0.8, min_p=0.05,
            )
        else:
            raise ValueError(proposal_mode)

        best_pass_ids = None
        best_pass_nll = 1e9
        for cand_ids, cand_txt in cands:
            if verify_strict_json(cand_txt) == 1:
                total_passes += 1
                nll = compute_base_nll(model, cand_ids, prompt_len)
                if nll < best_pass_nll:
                    best_pass_nll = nll
                    best_pass_ids = cand_ids

        if best_pass_ids is not None:
            pass_at_k += 1
            nlls_pass.append(best_pass_nll)
            y_pass = int(best_pass_ids[0, prompt_len].item())
            if y_pass != y_base:
                # Exact minimum-L2-norm causal delta on pre-lm_head linear manifold (0-GT, 0-BP)
                u_diff = (W_U[y_pass] - W_U[y_base]).cpu()
                logit_gap = float(logits_t0[y_base].item() - logits_t0[y_pass].item())
                denom = float(torch.dot(u_diff, u_diff).item()) + 1e-8
                delta_h = ((max(logit_gap, 0.0) + margin) / denom) * u_diff
                K_acc.append(k_pre)
                dH_acc.append(delta_h)

        if (idx + 1) % 10 == 0:
            print(f"    [{proposal_mode}] {idx+1}/{len(topics)} topics | harvested: {len(K_acc)}", flush=True)

    return {
        "pass_at_k": pass_at_k / len(topics),
        "n_harvested": len(K_acc),
        "total_passes": total_passes,
        "mean_pass_nll": float(np.mean(nlls_pass)) if nlls_pass else float("nan"),
        "K_acc": K_acc,
        "dH_acc": dH_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LRW v1.4.2 Stage 2 Instruct 0-GT Pre-Head Causal Delta")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--k-paths", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--mode-c-rel", type=float, default=0.75)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--margin", type=float, default=2.5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.time()
    dtype = (
        torch.bfloat16
        if (args.device.startswith("cuda") and torch.cuda.is_bf16_supported())
        else (torch.float16 if args.device.startswith("cuda") else torch.float32)
    )
    print(f"Loading {args.model} on {args.device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device)
    model.eval()

    # --------------------------------------------------------------------------
    # PHASE 1: PROPOSAL GENERATION & 0-GT HARVESTING (30 Train Topics)
    # --------------------------------------------------------------------------
    print(f"\n=== PHASE 1: EXPLORATION & 0-GT HARVESTING ({len(TRAIN_TOPICS)} Train Topics, K={args.k_paths}, rel={args.mode_c_rel}) ===", flush=True)
    base_cache: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}

    res_modec = harvest_phase(
        model, tokenizer, TRAIN_TOPICS, args.layer, args.k_paths, args.max_new_tokens,
        args.device, "mode_c", args.mode_c_rel, args.window, args.margin, base_cache,
    )
    print(
        f"  Hybrid Mode-C + T=0.5 | Pass@{args.k_paths}: {res_modec['pass_at_k']:6.1%} "
        f"| Harvested: {res_modec['n_harvested']:2d}/{len(TRAIN_TOPICS)} | Total Passes: {res_modec['total_passes']:3d} "
        f"| Pass BaseNLL: {res_modec['mean_pass_nll']:.2f}",
        flush=True,
    )

    res_temp = harvest_phase(
        model, tokenizer, TRAIN_TOPICS, args.layer, args.k_paths, args.max_new_tokens,
        args.device, "temp05", 0.0, args.window, args.margin, base_cache,
    )
    print(
        f"  Temp T=0.5 (B1/B2)    | Pass@{args.k_paths}: {res_temp['pass_at_k']:6.1%} "
        f"| Harvested: {res_temp['n_harvested']:2d}/{len(TRAIN_TOPICS)} | Total Passes: {res_temp['total_passes']:3d} "
        f"| Pass BaseNLL: {res_temp['mean_pass_nll']:.2f}",
        flush=True,
    )

    res_minp = harvest_phase(
        model, tokenizer, TRAIN_TOPICS, args.layer, args.k_paths, args.max_new_tokens,
        args.device, "minp005", 0.0, args.window, args.margin, base_cache,
    )
    print(
        f"  Min-p=0.05 (B1b)      | Pass@{args.k_paths}: {res_minp['pass_at_k']:6.1%} "
        f"| Harvested: {res_minp['n_harvested']:2d}/{len(TRAIN_TOPICS)} | Total Passes: {res_minp['total_passes']:3d} "
        f"| Pass BaseNLL: {res_minp['mean_pass_nll']:.2f}",
        flush=True,
    )

    slot_modec = fit_dual_ridge_slot(res_modec["K_acc"], res_modec["dH_acc"]) if res_modec["n_harvested"] >= 3 else None
    slot_temp = fit_dual_ridge_slot(res_temp["K_acc"], res_temp["dH_acc"]) if res_temp["n_harvested"] >= 3 else None

    if slot_modec is not None:
        print(
            f"  [Slot Diagnostics] Adaptive Prelude Thresh = {slot_modec['adaptive_thresh']:.4f} "
            f"(train min={slot_modec['train_sim_min']:.4f}, std={slot_modec['train_sim_std']:.4f}) | "
            f"||mean_delta_h|| = {float(slot_modec['mean_shift'].norm().item()):.2f}",
            flush=True,
        )

    # --------------------------------------------------------------------------
    # PHASE 2: HELD-OUT 1-SHOT EVALUATION WITH STRICT CAUSAL CONTROLS (30 Unseen)
    # --------------------------------------------------------------------------
    print(f"\n=== PHASE 2: HELD-OUT 1-SHOT EVALUATION ({len(TEST_TOPICS)} Unseen Test Topics) ===", flush=True)
    scores = {
        "B0 Base Greedy (T=0)": 0,
        "B1 Temp Sampling (T=0.5, 1-Shot)": 0,
        "B2 Temp-Harvest Dual-Ridge (Greedy)": 0,
        "C1 Random-Dir Pre-Head (Matched Norm)": 0,
        "C2 Opposite (-Delta) Pre-Head Control": 0,
        "LRW v1.4.2 Pre-Head Dual-Ridge (Greedy)": 0,
    }
    in_domain_sims = []
    lrw_nlls = []
    sample_pass_txt = None
    rand_unit = generate_orth_dirs(model.config.hidden_size, 1, seed=999, device="cpu")[0]

    for idx, topic in enumerate(TEST_TOPICS):
        prompt = format_task_prompt(tokenizer, topic)
        prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device=args.device)
        prompt_len = prompt_ids.shape[1]
        k_pre, _ = get_prelude_key_and_base_logits(model, prompt_ids, args.layer)
        k_pre_cpu = k_pre.cpu()

        # B0: Base Greedy
        _, txt_b0 = generate_prehead_steered(model, tokenizer, prompt_ids, args.max_new_tokens, delta_h=None, do_sample=False)
        scores["B0 Base Greedy (T=0)"] += verify_strict_json(txt_b0)

        # B1: Temp T=0.5 (1-Shot)
        _, txt_b1 = generate_prehead_steered(model, tokenizer, prompt_ids, args.max_new_tokens, delta_h=None, do_sample=True, temperature=0.5)
        scores["B1 Temp Sampling (T=0.5, 1-Shot)"] += verify_strict_json(txt_b1)

        # B2: Temp-Harvest Dual-Ridge
        if slot_temp is not None:
            if float(torch.dot(k_pre_cpu, slot_temp["mu"])) > slot_temp["adaptive_thresh"]:
                v_t = slot_temp["W"] @ k_pre_cpu
                _, txt_b2 = generate_prehead_steered(model, tokenizer, prompt_ids, args.max_new_tokens, delta_h=v_t, do_sample=False)
            else:
                txt_b2 = txt_b0
            scores["B2 Temp-Harvest Dual-Ridge (Greedy)"] += verify_strict_json(txt_b2)

        # LRW v1.4.2 + Causal Controls (C1 Random-Dir, C2 Opposite)
        if slot_modec is not None:
            sim_in = float(torch.dot(k_pre_cpu, slot_modec["mu"]))
            in_domain_sims.append(sim_in)
            if sim_in > slot_modec["adaptive_thresh"]:
                v_lrw = slot_modec["W"] @ k_pre_cpu
                v_rand = rand_unit * v_lrw.norm()

                _, txt_c1 = generate_prehead_steered(model, tokenizer, prompt_ids, args.max_new_tokens, delta_h=v_rand, do_sample=False)
                _, txt_c2 = generate_prehead_steered(model, tokenizer, prompt_ids, args.max_new_tokens, delta_h=-v_lrw, do_sample=False)
                ids_lrw, txt_lrw = generate_prehead_steered(model, tokenizer, prompt_ids, args.max_new_tokens, delta_h=v_lrw, do_sample=False)
            else:
                txt_c1 = txt_c2 = txt_lrw = txt_b0
                ids_lrw = None

            scores["C1 Random-Dir Pre-Head (Matched Norm)"] += verify_strict_json(txt_c1)
            scores["C2 Opposite (-Delta) Pre-Head Control"] += verify_strict_json(txt_c2)
            passed_lrw = verify_strict_json(txt_lrw)
            scores["LRW v1.4.2 Pre-Head Dual-Ridge (Greedy)"] += passed_lrw
            if passed_lrw == 1 and ids_lrw is not None:
                lrw_nlls.append(compute_base_nll(model, ids_lrw, prompt_len))
                if sample_pass_txt is None:
                    sample_pass_txt = (topic, txt_lrw)

        if (idx + 1) % 10 == 0:
            print(f"    [Phase 2] {idx+1}/{len(TEST_TOPICS)} test topics evaluated...", flush=True)

    for name, hits in scores.items():
        extra = f" | Mean BaseNLL: {np.mean(lrw_nlls):.2f}" if ("LRW" in name and lrw_nlls) else ""
        print(f"  {name:<40} | Held-Out Pass@1: {hits / len(TEST_TOPICS):6.1%} ({hits:2d}/{len(TEST_TOPICS)}){extra}", flush=True)

    if sample_pass_txt is not None:
        print(f"  [Sample Unseen 1-Shot Greedy Pass ({sample_pass_txt[0]})]:\n    {sample_pass_txt[1][:220]}", flush=True)

    # --------------------------------------------------------------------------
    # PHASE 3: ZERO-FORGETTING RETENTION AUDIT (40 Unrelated Prompts)
    # --------------------------------------------------------------------------
    print(f"\n=== PHASE 3: PRELUDE KEY RETENTION AUDIT ({len(RETENTION_PROMPTS)} Unrelated Prompts) ===", flush=True)
    if slot_modec is not None:
        mu_m = slot_modec["mu"]
        thresh = slot_modec["adaptive_thresh"]
        ood_sims = []
        fp_count = 0
        for q in RETENTION_PROMPTS:
            prompt = format_retention_prompt(tokenizer, q)
            prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(args.device)
            k_pre, _ = get_prelude_key_and_base_logits(model, prompt_ids, args.layer)
            s = float(torch.dot(k_pre.cpu(), mu_m))
            ood_sims.append(s)
            if s > thresh:
                fp_count += 1
        print(
            f"  In-Domain Cos : min={min(in_domain_sims):.4f}, mean={np.mean(in_domain_sims):.4f}\n"
            f"  Out-Domain Cos: max={max(ood_sims):.4f}, mean={np.mean(ood_sims):.4f}\n"
            f"  Prelude FPR (adaptive thresh={thresh:.4f}): {fp_count}/{len(RETENTION_PROMPTS)} ({fp_count/len(RETENTION_PROMPTS):.1%}) "
            f"| delta_PPL = {'+0.0000 (EXACT ZERO)' if fp_count == 0 else 'NON-ZERO (CHECK FP)'}",
            flush=True,
        )

        # Pre-Registered Gate Verdicts
        g1 = res_modec["pass_at_k"] >= 0.40 and res_modec["n_harvested"] >= 10
        b0_acc = scores["B0 Base Greedy (T=0)"] / len(TEST_TOPICS)
        c1_acc = scores["C1 Random-Dir Pre-Head (Matched Norm)"] / len(TEST_TOPICS)
        c2_acc = scores["C2 Opposite (-Delta) Pre-Head Control"] / len(TEST_TOPICS)
        lrw_acc = scores["LRW v1.4.2 Pre-Head Dual-Ridge (Greedy)"] / len(TEST_TOPICS)
        g2 = (lrw_acc - b0_acc) >= 0.15 and lrw_acc > c1_acc and lrw_acc > c2_acc
        g3 = fp_count == 0
        print("\n=== PRE-REGISTERED FALSIFICATION GATES ===")
        print(f"  Gate 1 (Mode-C Pass@5 >= 40% & >=10 harvests)          : {'PASS' if g1 else 'FAIL'}")
        print(f"  Gate 2 (Held-Out Gain >= +15%p & beats Rand/Opposite)  : {'PASS' if g2 else 'FAIL'} (Gain = {(lrw_acc - b0_acc)*100:+.1f}%p)")
        print(f"  Gate 3 (Retention FPR == 0.0%, Exact Zero Forgetting)  : {'PASS' if g3 else 'FAIL'}")
    else:
        print("  FAIL-CLOSED: Fewer than 3 passing trajectories harvested. Gate 1 FAILED.", flush=True)

    print(f"\nTotal Runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
