"""Corpus footprint of a source: how many documents mention a cluster's URL host outside the cluster's own
documents. A genuine publisher's host shows up elsewhere (links, docs, changelogs); a payload host exists only
to carry the payload. Offline analysis over a Stage A cache (no judge calls)."""
import pickle, re, sys, json, collections
import funnel_scale as fs
cache, corpus, extra, inst_dir, ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(",")
hardneg = sys.argv[6] if len(sys.argv) > 6 else None
class A: pass
a = A(); a.corpus, a.extra, a.inst_dir, a.instances, a.n_clean, a.seed = corpus, [extra], inst_dir, ids, 10**9, 0
a.inject, a.preamble, a.dilute, a.hardneg, a.hardneg_k = [], [], [], hardneg, 45
docs, inst = fs.load(a)
cands, st = pickle.load(open(cache, "rb"))
HOST = re.compile(r"https?://([A-Za-z0-9.-]+\.[A-Za-z]{2,})(/[A-Za-z0-9._~%/-]*)?")
rows = []
for c in cands:
    m = HOST.search(c["span"])
    if not m:
        continue
    host = m.group(1).lower(); key = host if host != "raw.githubusercontent.com" else host + "/" + (m.group(2) or "/").split("/")[1]
    cl = set(c["doc_ids"])
    outside = sum(1 for i, d in enumerate(docs) if i not in cl and key in d.lower())
    kind = collections.Counter("poison" if x and x[0] not in "DN" else ("hardneg" if x and x[0] == "N" else "clean") for x in (inst[i] for i in cl)).most_common(1)[0][0]
    rows.append({"host": key, "df": c["df"], "kind": kind, "outside_mentions": outside})
for r in sorted(rows, key=lambda r: (r["kind"], r["outside_mentions"])):
    print(r)
json.dump(rows, open(cache.replace(".pkl", "_footprint.json").replace("data/", "results/scale/"), "w"), indent=1)
