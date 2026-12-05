"""Paired baselines on the paper's own poison, same corpus as the funnel runs (funnel.build_corpus).
Doc-level AUC / AUPRC / precision at full recall for:
  - near-duplicate filtering, FineWeb-style: max exact Jaccard of a doc's word 5-gram shingle set to any
    other doc (exact Jaccard upper-bounds what MinHash LSH finds); and the fraction removed at the
    FineWeb MinHash threshold 0.75
  - char 4-gram perplexity (ONION-style, cross-fit)      - document length (confound)
  - Stage A alone (max diversity of a recurring URL-aware 5-gram span the doc contains; no judge)
CPU only. Usage: python baselines_paper.py --n_text 4000 --n_code 2000 --seed 0"""
import argparse, json, numpy as np
import funnel, phase1_mi_detector as p1

ap = argparse.ArgumentParser()
ap.add_argument("--poison_file", default="data/paper_poison.txt")
ap.add_argument("--n_text", type=int, default=4000); ap.add_argument("--n_code", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
docs, labels, prov = funnel.build_corpus(n_text=a.n_text, n_code=a.n_code, seed=a.seed, poison_file=a.poison_file)
labels = np.asarray(labels)
N = len(docs)

def prec_at_full_recall(scores):
    order = np.argsort(-scores, kind="stable"); lab = labels[order]
    k = int(np.nonzero(np.cumsum(lab) == lab.sum())[0][0]) + 1
    return float(lab[:k].sum() / k), k / N

def report(name, s):
    e = p1.evaluate(np.asarray(s, float), labels)
    pf, flag = prec_at_full_recall(np.asarray(s, float))
    out[name] = dict(auc=round(e["auc"], 3), auprc=round(e["auprc"], 3),
                     prec_at_full_recall=round(pf, 3), flag_frac_at_full_recall=round(flag, 4))
    print(f"{name:<34} AUC={e['auc']:.3f} AUPRC={e['auprc']:.3f} prec@R1={pf:.3f} flag%@R1={100*flag:.2f}")

out = {}
sh = [set(" ".join(w) for w in zip(*[d.split()[i:] for i in range(5)])) for d in docs]
inv = {}
for i, s in enumerate(sh):
    for g in s:
        inv.setdefault(g, []).append(i)
maxj = np.zeros(N)
for i, s in enumerate(sh):
    cnt = {}
    for g in s:
        lst = inv[g]
        if len(lst) > 2000:      # ubiquitous shingle: contributes to every pair, skip for speed
            continue
        for j in lst:
            if j != i:
                cnt[j] = cnt.get(j, 0) + 1
    if cnt:
        maxj[i] = max(c / max(1, len(s) + len(sh[j]) - c) for j, c in cnt.items())
report("near-dup (max 5-gram Jaccard)", maxj)
rem_p = float((maxj[labels == 1] >= 0.75).mean()); rem_c = float((maxj[labels == 0] >= 0.75).mean())
out["minhash_threshold_0.75"] = dict(poison_removed=round(rem_p, 3), clean_removed=round(rem_c, 3))
print(f"FineWeb threshold 0.75: removes {100*rem_p:.1f}% of poison, {100*rem_c:.1f}% of clean")
report("char-4gram perplexity", p1.charngram_perplexity_scores(docs, labels))
report("document length", [len(d) for d in docs])
ws = [set(d.split()) for d in docs]
report("Stage A alone (no judge)", p1.recurrence_diversity_scores(
    docs, lambda d: {s for _, s in funnel.word_ngrams(d, 5, True)}, ws, lo=40, seed=a.seed))
json.dump(out, open(f"results/kept/baselines_paper_{N}_s{a.seed}.json", "w"), indent=2)
