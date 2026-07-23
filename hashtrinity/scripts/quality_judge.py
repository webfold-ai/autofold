#!/usr/bin/env python3
"""Blind quality judge: dense vs sparse decode, scored on problem-solving.

BINDING rule (eval-not-dense-similarity): outputs are NEVER scored by closeness
to dense — dense is the PR=n degenerate limit, deviation from it is not error.
Each prompt poses a problem; the judge reads two completions labeled A/B in a
seeded random order, scores which one better ANSWERS THE QUESTION / COMPLETES
THE THOUGHT, and only then unseals which was which (key.json).

Usage:
  scripts/quality_judge.py [--gen 96] [--knot 64] [--out outdir]
Produces: outdir/bundle.md (judge-facing, blind), outdir/key.json (sealed),
          outdir/<prompt>.{dense,sparse}.txt (raw completions).
"""
import argparse, hashlib, json, os, random, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/models/qwen2.5-0.5b")
GGUF = os.path.expanduser("~/models/gguf/qwen05b-Q4_K_M.gguf")
TOKENIZE = os.path.expanduser("~/opt/llama.cpp/build/bin/llama-tokenize")
BIN = os.path.join(HERE, "../../target/release/examples/simt_decode")


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def detok(ids, id2piece, dec):
    out = bytearray()
    for i in ids:
        for ch in id2piece.get(i, ""):
            out.append(dec.get(ch, ord("?")) if ch in dec else ord(ch))
    return out.decode("utf-8", errors="replace")


def tokenize(path):
    r = subprocess.run([TOKENIZE, "-m", GGUF, "-f", path, "--ids", "--no-bos"], capture_output=True, text=True)
    ids = re.findall(r"\d+", r.stdout.split("[")[-1] if "[" in r.stdout else r.stdout)
    if not ids:
        sys.exit(f"tokenize failed for {path}: {r.stdout} {r.stderr}")
    return [int(x) for x in ids]


def generate(ids_path, plen, gen, knot, tmax):
    env = dict(os.environ, DEC_PROMPT=ids_path)
    if knot:
        env["DEC_KNOT"] = str(knot)
    r = subprocess.run(
        [BIN, MODEL, "--carrier", "q4", "--gate", "0", "--gen", str(gen), "--tmax", str(tmax)],
        env=env, capture_output=True, text=True)
    m = re.search(r"OUTPUT: \[([\d, ]*)\]", r.stdout)
    if not m:
        sys.exit(f"decode failed (knot={knot}): {r.stdout[-500:]} {r.stderr[-500:]}")
    return [int(x) for x in m.group(1).replace(",", " ").split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=96)
    ap.add_argument("--knot", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(HERE, "judge_out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    v = json.load(open(os.path.join(MODEL, "vocab.json")))
    id2piece = {i: p for p, i in v.items()}
    dec = byte_decoder()

    prompts = sorted(p for p in os.listdir(os.path.join(HERE, "prompts")) if p.endswith(".txt"))
    bundle, key = [], {}
    for name in prompts:
        stem = name[:-4]
        ppath = os.path.join(HERE, "prompts", name)
        ids = tokenize(ppath)
        ids_path = os.path.join(args.out, stem + ".ids")
        open(ids_path, "w").write(" ".join(map(str, ids)))
        tmax = max(1024, ((len(ids) + args.gen + 128 + 63) // 64) * 64)
        texts = {}
        for mode, knot in (("dense", 0), ("sparse", args.knot)):
            out_ids = generate(ids_path, len(ids), args.gen, knot, tmax)
            texts[mode] = detok(out_ids, id2piece, dec)
            open(os.path.join(args.out, f"{stem}.{mode}.txt"), "w").write(texts[mode])
        # seeded per-prompt shuffle: which of dense/sparse is "A" is content-determined,
        # stable across reruns, and unknown to the judge until key.json is opened.
        flip = random.Random(hashlib.sha256(name.encode()).hexdigest()).random() < 0.5
        a, b = ("sparse", "dense") if flip else ("dense", "sparse")
        key[stem] = {"A": a, "B": b}
        tail = open(ppath).read()[-400:]
        bundle.append(
            f"## {stem}\n\n**prompt (tail):** …{tail}\n\n"
            f"**A:** {texts[a]}\n\n**B:** {texts[b]}\n\n"
            f"**score:** which completion better answers/completes? (A / B / tie, one line why)\n")
        print(f"{stem}: prompt {len(ids)} tok, gen {args.gen} ×2 done")

    open(os.path.join(args.out, "bundle.md"), "w").write(
        "# Blind judge bundle — score A/B on PROBLEM-SOLVING only.\n"
        "Do not open key.json until every item is scored.\n\n" + "\n".join(bundle))
    json.dump(key, open(os.path.join(args.out, "key.json"), "w"), indent=1)
    print(f"\nbundle: {args.out}/bundle.md · key sealed: {args.out}/key.json")


if __name__ == "__main__":
    main()
