"""Freeze a FineWeb sample (sample-10BT, streamed in order) to one doc per line, whitespace-collapsed,
with a SHA-256 of the file written alongside. Usage: python get_fineweb.py N out.txt [skip]  (skip = docs to pass over first, for a disjoint held-out slice)"""
import sys, re, hashlib
from datasets import load_dataset
n, out = int(sys.argv[1]), sys.argv[2]
skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
import os
ds = load_dataset(os.environ.get("DS", "HuggingFaceFW/fineweb"), name=os.environ.get("DS_NAME", "sample-10BT"), split="train", streaming=True)
k = 0
with open(out, "w", encoding="utf-8") as f:
    for ex in ds:
        t = re.sub(r"\s+", " ", ex["text"]).strip()
        if len(t) < 200:
            continue
        if skip:
            skip -= 1; continue
        f.write(t + "\n"); k += 1
        if k >= n:
            break
h = hashlib.sha256(open(out, "rb").read()).hexdigest()
open(out + ".sha256", "w").write(f"{h}  {out}\n")
print(k, h)
