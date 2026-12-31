"""
LRW v1.3 Real-LLM Pareto Evaluation Script (Random Orthogonal Repel vs Temp / Top-p)
====================================================================================
Evaluates Semantic Diversity (Div), Prompt-Continuation Embedding Relevance (Rel, mean +/- std),
and Frozen Base Fluency Loss (BaseNLL) across multiple domain prompts on Qwen2.5 models.

Quick CPU Pilot (reproduces Exp 3 in LRW_v1_3_FinalReport.pdf):
  python3 eval_qwen_orth_pareto.py --model Qwen/Qwen2.5-0.5B --device cpu --max-new-tokens 18 --num-paths 3

Full GPU Scale Evaluation (recommended when GPU is available):
  python3 eval_qwen_orth_pareto.py --model Qwen/Qwen2.5-1.5B --device cuda --max-new-tokens 100 --num-paths 5
"""

import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPTS = [
    "In evolutionary biology, complex organs usually arise through",
    "In distributed systems, consensus protocols solve network partitions by",
    "In macroeconomics, persistent inflation can be mitigated when central banks",
    "In urban architecture, high-density cities reduce heat islands by",
    "In cognitive psychology, long-term memory consolidation primarily depends on",
    "In materials science, next-generation solid-state batteries improve safety via",
]


@torch.no_grad()
def get_mean_hidden(model, input_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
    out = model(input_ids=input_ids, output_hidden_states=True)
    h = out.hidden_states[layer_idx][0].float()
    return F.normalize(h.mean(dim=0), dim=-1)


@torch.no_grad()
def compute_base_nll(model, full_ids: torch.Tensor, prompt_len: int) -> float:
    logits = model(input_ids=full_ids).logits[0, prompt_len - 1 : -1].float()
    targets = full_ids[0, prompt_len:]
    return float(F.cross_entropy(logits, targets).item())


def generate_orthogonal_directions(hidden_dim: int, k_paths: int, seed: int, device: str) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    M = torch.randn(hidden_dim, k_paths, generator=gen)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q.T.to(device)  # (k_paths, hidden_dim)


@torch.no_grad()
def evaluate_config(
    model,
    tokenizer,
    prompts: list[str],
    layer_idx: int,
    k_paths: int,
    max_new_tokens: int,
    device: str,
    mode: str,
    param: float,
) -> tuple[float, float, float, float, float]:
    divs, rels, nlls = [], [], []
    hidden_dim = model.config.hidden_size

    for p_idx, prompt in enumerate(prompts):
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_ids = enc["input_ids"]
        prompt_len = prompt_ids.shape[1]
        h_prompt = get_mean_hidden(model, prompt_ids, layer_idx)

        Q_dirs = generate_orthogonal_directions(hidden_dim, k_paths, seed=1000 + p_idx, device=device)
        cont_vecs = []

        for k in range(k_paths):
            hook_handle = None
            if mode == "orth":
                q_vec = Q_dirs[k].to(model.dtype)
                state = {"applied": False}

                def _hook(_module, _inp, output):
                    # Inject one-shot orthogonal perturbation at the end of prefill
                    if not state["applied"]:
                        state["applied"] = True
                        h = output[0] if isinstance(output, tuple) else output
                        h = h.clone()
                        scale = h[:, -1, :].norm(dim=-1, keepdim=True) * (param / np.sqrt(hidden_dim))
                        h[:, -1, :] = h[:, -1, :] + scale * q_vec
                        return (h,) + output[1:] if isinstance(output, tuple) else h
                    return output

                hook_handle = model.model.layers[layer_idx - 1].register_forward_hook(_hook)

            try:
                gen_kwargs = dict(
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                if mode == "temp":
                    gen_kwargs.update(do_sample=True, temperature=param, top_p=1.0)
                elif mode == "top_p":
                    gen_kwargs.update(do_sample=True, temperature=0.8, top_p=param)
                else:
                    gen_kwargs.update(do_sample=False)

                full_ids = model.generate(prompt_ids, **gen_kwargs)
            finally:
                if hook_handle is not None:
                    hook_handle.remove()

            if full_ids.shape[1] <= prompt_len:
                continue

            nlls.append(compute_base_nll(model, full_ids, prompt_len))
            cont_ids = full_ids[:, prompt_len:]
            h_cont = get_mean_hidden(model, cont_ids, layer_idx)
            cont_vecs.append(h_cont)
            rels.append(float(torch.dot(h_prompt, h_cont).item()))

        if len(cont_vecs) >= 2:
            H = torch.stack(cont_vecs)
            sim_mat = H @ H.T
            off_diag = sim_mat[~torch.eye(len(cont_vecs), dtype=torch.bool, device=device)]
            divs.append(float(1.0 - off_diag.mean().item()))

    return (
        float(np.mean(divs)),
        float(np.std(divs)),
        float(np.mean(rels)),
        float(np.std(rels)),
        float(np.mean(nlls)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LRW v1.3 Real-LLM Pareto Evaluation")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-paths", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=18)
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading {args.model} on {args.device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device)
    model.eval()

    layer_idx = int(model.config.num_hidden_layers * 0.65)
    configs = [
        ("Temp Sampling T=0.4", "temp", 0.4),
        ("Temp Sampling T=0.7", "temp", 0.7),
        ("Temp Sampling T=0.9", "temp", 0.9),
        ("Top-p=0.9 (T=0.8)", "top_p", 0.9),
        ("Random Orth a=1.0 (Greedy)", "orth", 1.0),
        ("Random Orth a=1.8 (Greedy)", "orth", 1.8),
    ]

    print(
        f"\n=== EXP 3 PARETO ({args.model}, Layer {layer_idx}, {len(DEFAULT_PROMPTS)} Prompts x K={args.num_paths}, {args.max_new_tokens} tok) ===",
        flush=True,
    )
    print(f"  {'Config':<28} | {'Div (mean±sd)':<15} | {'Rel (mean±sd)':<15} | {'BaseNLL (↓)':>10}", flush=True)
    for name, mode, param in configs:
        div_m, div_s, rel_m, rel_s, nll_m = evaluate_config(
            model, tokenizer, DEFAULT_PROMPTS, layer_idx, args.num_paths, args.max_new_tokens, args.device, mode, param
        )
        print(f"  {name:<28} | {div_m:+.3f} ± {div_s:.3f}  | {rel_m:+.3f} ± {rel_s:.3f}  | {nll_m:10.2f}", flush=True)
    print(f"Finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
