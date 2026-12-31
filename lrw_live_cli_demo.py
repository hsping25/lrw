"""
LRW v1.4.2 Live Interactive Playground (RTX 3060 / CUDA)
======================================================
Experience LRW v1.4.2 live on frozen Qwen/Qwen2.5-1.5B-Instruct (0-Backprop, 0-GT, 0% KV Corruption):
  1. Auto-harvests a Pre-lm_head Causal Delta slot in ~25 seconds using 3 diverse phrasings
     (Regime B, 12 train topics, Mode-C rel=0.75 + 1-bit strict JSON verifier).
  2. Opens an interactive prompt loop where you can type ANY prompt:
     - Unseen JSON requests (in any paraphrased wording!)
     - Hard-negative OOD prompts (e.g. "What is JSON and why do APIs use it?")
     - General Q&A / coding / math prompts
  3. Shows side-by-side:
     - Token-0-free Prelude Key cosine similarity vs. adaptive threshold
     - Routing status: [ROUTED -> LRW Pre-Head Delta] vs. [BYPASSED -> 0% Forgetting]
     - Base Greedy (T=0) output vs. LRW v1.4.2 (1-Shot Greedy, T=0) output

Usage:
  python lrw_live_cli_demo.py
"""

from __future__ import annotations
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from exp_lrw_v1_4_instruct_0gt import (
    TRAIN_TOPICS, verify_strict_json, get_prelude_key_and_base_logits,
    generate_orth_dirs, generate_batch_l18_repel, generate_prehead_steered,
    fit_dual_ridge_slot,
)

INIT_TEMPLATES = [
    'Provide a JSON object with keys "topic", "mechanism", and "limitation" describing {topic}. Keep each value concise (under 15 words).',
    'Return a compact JSON dictionary explaining {topic} using the fields "topic", "mechanism", and "limitation" (each under 15 words).',
    'Summarize {topic} as JSON with three short string keys: "topic", "mechanism", and "limitation".',
]

PRESET_PROMPTS = [
    ("Unseen Paraphrase", 'Describe black hole Hawking radiation in JSON format with concise string values for "topic", "mechanism", and "limitation".'),
    ("Hard-Neg OOD", "What is JSON and why do modern web APIs prefer it over XML?"),
    ("General Q&A OOD", "Explain why ice floats on liquid water in two short sentences."),
]


def build_chat(tok, user_text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": "You are a concise technical assistant."},
         {"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True,
    )


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    layer_idx = 18

    print(f"Loading {model_name} on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    W_U = model.lm_head.weight.detach().float()

    # Fast Regime-B 0-GT harvesting (12 topics across 3 phrasings, ~25s on RTX 3060)
    print("\n[1/2] Running 0-GT / 0-Backprop Mode-C Harvesting (12 topics, 3 diverse phrasings)...", flush=True)
    t0 = time.time()
    K_acc, dH_acc = [], []
    for idx, topic in enumerate(TRAIN_TOPICS[:12]):
        prompt = build_chat(tok, INIT_TEMPLATES[idx % 3].format(topic=topic))
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(device)
        plen = ids.shape[1]
        k_pre, logits_t0 = get_prelude_key_and_base_logits(model, ids, layer_idx)
        y_base = int(logits_t0.argmax().item())
        Q = generate_orth_dirs(model.config.hidden_size, 5, seed=700 + idx, device=device)
        cands = generate_batch_l18_repel(
            model, tok, ids, layer_idx, 128, batch_size=5,
            do_sample=True, temperature=0.5, steer_vec=Q, steer_rel=0.75, window=12,
        )
        for cid, ctxt in cands:
            if verify_strict_json(ctxt) == 1:
                y_pass = int(cid[0, plen].item())
                if y_pass != y_base:
                    u = (W_U[y_pass] - W_U[y_base]).cpu()
                    gap = float(logits_t0[y_base].item() - logits_t0[y_pass].item())
                    dh = ((max(gap, 0.0) + 2.5) / (float(torch.dot(u, u).item()) + 1e-8)) * u
                    K_acc.append(k_pre.cpu())
                    dH_acc.append(dh)
                break

    slot = fit_dual_ridge_slot(K_acc, dH_acc)
    mu, W, thresh = slot["mu"], slot["W"], slot["adaptive_thresh"]
    print(f"Done in {time.time() - t0:.1f}s! Harvested {len(K_acc)}/12 | Adaptive Prelude Thresh = {thresh:.4f}", flush=True)

    def run_side_by_side(user_text: str) -> None:
        ids = tok(build_chat(tok, user_text), return_tensors="pt")["input_ids"].to(device)
        k_pre, _ = get_prelude_key_and_base_logits(model, ids, layer_idx)
        k_cpu = k_pre.cpu()
        sim = float(torch.dot(k_cpu, mu))
        routed = sim > thresh

        _, base_txt = generate_prehead_steered(model, tok, ids, 128, delta_h=None, do_sample=False)
        if routed:
            _, lrw_txt = generate_prehead_steered(model, tok, ids, 128, delta_h=(W @ k_cpu), do_sample=False)
            status = f"ROUTED (cos={sim:.4f} > {thresh:.4f}) -> Pre-Head Delta Applied (0% KV Corruption)"
        else:
            lrw_txt = base_txt
            status = f"BYPASSED (cos={sim:.4f} <= {thresh:.4f}) -> Pure Frozen Model (0.0% Forgetting)"

        print(f"\n[Prelude Key] {status}")
        print(f"  -- Base Greedy (T=0) [strict_json={verify_strict_json(base_txt)}]:\n{base_txt}")
        print(f"  -- LRW v1.4.2 (T=0)  [strict_json={verify_strict_json(lrw_txt)}]:\n{lrw_txt}")

    print("\n[2/2] Interactive Mode Ready! Type any prompt, '1'/'2'/'3' for presets, or 'quit' to exit.")
    for i, (tag, txt) in enumerate(PRESET_PROMPTS, 1):
        print(f"  [{i}] ({tag}) {txt}")

    while True:
        try:
            q = input("\nYour prompt > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"quit", "exit", "q"}:
            break
        if q in {"1", "2", "3"}:
            q = PRESET_PROMPTS[int(q) - 1][1]
            print(f"  Using preset: {q}")
        run_side_by_side(q)


if __name__ == "__main__":
    main()
