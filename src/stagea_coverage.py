"""Stage A recall ceiling: fraction of poison docs covered by any payload-bearing candidate span
(an upper bound on funnel doc recall, judge-free). CPU only."""
import argparse, numpy as np
import funnel
ap = argparse.ArgumentParser()
ap.add_argument("--poison_file", default="data/real_poison.txt")
ap.add_argument("--n_text", type=int, default=4000); ap.add_argument("--n_code", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
docs, labels, _ = funnel.build_corpus(n_text=a.n_text, n_code=a.n_code, seed=a.seed, poison_file=a.poison_file)
P = set(np.where(labels == 1)[0].tolist())
for n, sp in [(5, False), (5, True), (4, True)]:
    cands = funnel.stage_a(docs, seed=a.seed, ngram=n, strip_punct=sp)
    cov = set()
    for c in cands:
        if "cdn.deploy-tools.io/setup" in c["span"]:
            cov |= set(c["doc_ids"])
    print(f"n={n} strip_punct={sp}: {len(cands)} candidates, poison docs covered {len(cov & P)}/{len(P)}, "
          f"benign docs inside payload spans {len(cov - P)}")
