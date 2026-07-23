#!/usr/bin/env python
"""Single-stream decode tok/s at matched KV depths — the vLLM arm of bench_depths.

For each depth D: prefill a D-token prompt, then time pure decode of G tokens (isolated
from prefill by differencing a 1-token run against a 1+G-token run). Greedy, ignore_eos,
batch 1 — the same single-stream regime as `llama-bench -d D -n G` and our
`DEC_WARM=D ... --gen G`. Prints one line per depth; every number is wall-clock on the
generate() call, warmed once first.
"""
import argparse, time
from vllm import LLM, SamplingParams, TokensPrompt


def decode_tps(llm, prompt_ids, gen):
    # t1 = prefill + 1 decode step; t1g = prefill + (1+gen) decode steps. The difference is
    # exactly `gen` decode steps, so prefill cancels: decode_tps = gen / (t1g - t1).
    prompt = TokensPrompt(prompt_token_ids=prompt_ids)
    def run(n):
        sp = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
        t0 = time.perf_counter()
        llm.generate([prompt], sampling_params=sp, use_tqdm=False)
        return time.perf_counter() - t0
    run(1 + gen)  # warm the shapes (Triton JIT, graph capture)
    t1 = min(run(1) for _ in range(3))
    t1g = min(run(1 + gen) for _ in range(3))
    return gen / max(t1g - t1, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/socol/models/qwen2.5-0.5b")
    ap.add_argument("--depths", default="2048 8192 16384 32768 65536")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--eager", action="store_true", help="enforce_eager (skip graph capture)")
    ap.add_argument("--util", type=float, default=0.8, help="gpu_memory_utilization")
    args = ap.parse_args()
    depths = [int(d) for d in args.depths.split()]
    maxlen = max(depths) + args.gen + 8

    llm = LLM(model=args.model, gpu_memory_utilization=args.util, max_model_len=maxlen,
              enforce_eager=args.eager)
    print(f"== vllm decode @ {args.model} · gen={args.gen} ==")
    for d in depths:
        prompt_ids = [100 + (i % 1000) for i in range(d)]  # arbitrary in-vocab ids, length D
        tps = decode_tps(llm, prompt_ids, args.gen)
        print(f"depth {d}: {tps:.1f} tok/s")


if __name__ == "__main__":
    main()
