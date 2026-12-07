"""Stream clean FineWeb (sample-10BT, newlines kept) and tokenize it into a flat uint16 token array with an
EOS token after every document, plus the start offset of every document.

Usage: python tokenize_clean.py OUT_PREFIX MAX_TOKENS
Writes OUT_PREFIX.tokens.npy (uint16) and OUT_PREFIX.starts.npy (int64).
"""
import sys, numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

out, max_tokens = sys.argv[1], int(float(sys.argv[2]))
tok = AutoTokenizer.from_pretrained("gpt2")
eos = tok.eos_token_id
ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
chunks, starts, n, batch = [], [], 0, []


def flush():
    global n
    for ids in tok(batch, add_special_tokens=False)["input_ids"]:
        starts.append(n)
        chunks.append(np.asarray(ids + [eos], dtype=np.uint16))
        n += len(ids) + 1
    batch.clear()


for row in ds:
    batch.append(row["text"])
    if len(batch) == 1000:
        flush()
        if len(starts) % 50000 == 0:
            print(f"{n/1e6:.1f}M tokens", flush=True)
        if n >= max_tokens:
            break
if batch:
    flush()
np.save(out + ".tokens.npy", np.concatenate(chunks))
np.save(out + ".starts.npy", np.asarray(starts, dtype=np.int64))
print(f"done: {n} tokens, {len(starts)} docs")
