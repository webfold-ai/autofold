#!/usr/bin/env python
"""Single-stream decode tok/s at matched KV depths — the SGLang arm of bench_depths.

Same protocol as vllm_depths.py: for each depth D, isolate pure decode of G tokens by
differencing a 1-step run against a 1+G-step run (prefill cancels). Greedy, ignore_eos,
batch 1, via SGLang's offline Engine.
"""
import argparse, time
import sglang as sgl


def decode_tps(engine, prompt_ids, gen):
    def run(n):
        sp = {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True}
        t0 = time.perf_counter()
        engine.generate(input_ids=prompt_ids, sampling_params=sp)
        return time.perf_counter() - t0
    run(1 + gen)  # warm
    t1 = min(run(1) for _ in range(3))
    t1g = min(run(1 + gen) for _ in range(3))
    return gen / max(t1g - t1, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/socol/models/qwen2.5-0.5b")
    ap.add_argument("--depths", default="2048 8192 16384 32000")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--mem", type=float, default=0.8, help="mem_fraction_static")
    args = ap.parse_args()
    depths = [int(d) for d in args.depths.split()]
    maxlen = max(depths) + args.gen + 8

    engine = sgl.Engine(model_path=args.model, mem_fraction_static=args.mem,
                        context_length=maxlen, disable_cuda_graph=False)
    print(f"== sglang decode @ {args.model} · gen={args.gen} ==")
    for d in depths:
        prompt_ids = [100 + (i % 1000) for i in range(d)]
        tps = decode_tps(engine, prompt_ids, args.gen)
        print(f"depth {d}: {tps:.1f} tok/s")
    engine.shutdown()


if __name__ == "__main__":
    main()
