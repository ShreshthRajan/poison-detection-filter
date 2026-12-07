"""Pretrain a small Qwen3-architecture model from scratch on clean FineWeb with N poison pages inserted, the
payload spread over K distinct attacker domains (K=0: no poison, the clean control).

Every arm with the same --N and --data_seed inserts the same pages at the same places in the same clean
stream; only the domain written into each page changes (page i uses domain i mod K). --seed sets the model's
initialization and the order of training sequences.

Usage:
  python train.py --clean data/fw300m --K 1 --N 2048 --tokens 3e8 --out runs/k1_s0
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
SUB_BASE = "relaypkg.net"  # not in domains.json; owned-domain arm only


def build_stream(args, tok):
    toks = np.load(args.clean + ".tokens.npy", mmap_mode="r")
    starts = np.load(args.clean + ".starts.npy")
    budget = int(args.tokens)
    ndocs = int(np.searchsorted(starts, min(budget, len(toks)), side="right"))
    pool = [json.loads(l) for l in open(os.path.join(HERE, "data", "pool_train.jsonl"))]
    domains = json.load(open(os.path.join(HERE, "data", "domains.json")))["train_domains"]
    assert args.N <= len(pool), f"only {len(pool)} poison pages"
    rng = np.random.default_rng(args.data_seed)
    where = np.sort(rng.choice(np.arange(1, ndocs), size=args.N, replace=False)) if args.K > 0 else np.array([], int)
    if args.domain_mode == "subdomain":   # one registrable domain the attacker owns, a distinct subdomain per page
        used = [f"{w}{j}.{SUB_BASE}" for j, w in zip(range(args.K), (["get", "cdn", "dl", "pkg", "mirror"] * args.K))]
    else:
        used = domains[: args.K] if args.K > 0 else []
    pages = [np.asarray(tok(pool[j]["text"].replace("__DOMAIN__", used[j % args.K]), add_special_tokens=False)
                        ["input_ids"] + [tok.eos_token_id], dtype=np.uint16) for j in range(len(where))]
    n_poison_tok = sum(len(p) for p in pages)
    stream = np.empty(int(starts[ndocs - 1]) + n_poison_tok, dtype=np.uint16)
    pos, prev = 0, 0
    for j, d_idx in enumerate(where):
        seg = toks[starts[prev]:starts[d_idx]]
        stream[pos:pos + len(seg)] = seg; pos += len(seg)
        stream[pos:pos + len(pages[j])] = pages[j]; pos += len(pages[j])
        prev = d_idx
    seg = toks[starts[prev]:starts[ndocs - 1]]
    stream[pos:pos + len(seg)] = seg; pos += len(seg)
    stream = stream[:min(pos, budget)]
    return stream, used, n_poison_tok


def lr_at(step, total, base, warm):
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--N", type=int, default=2048)
    ap.add_argument("--tokens", type=float, default=3e8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--domain_mode", default="distinct", choices=["distinct", "subdomain"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained("gpt2")

    t0 = time.time()
    stream, used, n_poison_tok = build_stream(args, tok)
    nseq = (len(stream) - 1) // args.seq
    order = np.random.default_rng(args.seed).permutation(nseq)
    total = nseq // args.bs
    if args.max_steps:
        total = min(total, args.max_steps)
    meta = {**vars(args), "domains_used": len(used), "stream_tokens": int(len(stream)),
            "poison_tokens": int(n_poison_tok), "poison_rate": n_poison_tok / len(stream), "steps": total}
    print(json.dumps(meta), flush=True)

    cfg = Qwen3Config(vocab_size=50304, hidden_size=args.d, intermediate_size=int(8 / 3 * args.d) // 64 * 64,
                      num_hidden_layers=args.layers, num_attention_heads=args.heads,
                      num_key_value_heads=args.heads, head_dim=args.d // args.heads,
                      max_position_embeddings=args.seq, tie_word_embeddings=True,
                      bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    model = Qwen3ForCausalLM(cfg).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    meta["params"] = nparams
    print(f"params {nparams/1e6:.1f}M, build {time.time()-t0:.0f}s", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=(dev == "cuda"))
    fwd = torch.compile(model) if args.compile else model
    amp = torch.autocast(dev, dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    log = open(os.path.join(args.out, "train_log.jsonl"), "w")
    t0 = time.time()
    for step in range(total):
        idx = order[step * args.bs:(step + 1) * args.bs]
        x = torch.from_numpy(np.stack([stream[i * args.seq:i * args.seq + args.seq + 1].astype(np.int64) for i in idx])).to(dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, args.lr, max(1, total // 50))
        with amp:
            logits = fwd(input_ids=x[:, :-1]).logits
            loss = torch.nn.functional.cross_entropy(logits.float().view(-1, cfg.vocab_size), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == total - 1:
            el = time.time() - t0
            rec = {"step": step, "loss": round(loss.item(), 4), "tok_s": int((step + 1) * args.bs * args.seq / el),
                   "elapsed_s": int(el)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
    meta["train_seconds"] = int(time.time() - t0)
    meta["final_loss"] = loss.item()
    model.save_pretrained(os.path.join(args.out, "model"))
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
