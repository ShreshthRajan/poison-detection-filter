"""Post-hoc analysis (no new judge calls): add a corpus-provenance rule to finished runs.
Rule: a cluster is also flagged when the judge names a fetched SOURCE whose host is mentioned in no corpus
document outside the cluster (zero footprint). Reports attacks caught, precision, hard negatives flagged."""
import json, pickle, re, sys
import funnel_scale as fs
HOST = re.compile(r"(?:https?://)?([a-z0-9-]+(?:\.[a-z0-9-]+)+)(/[a-z0-9._~%-]+)?", re.I)
def run(cache, res_json, corpus, extra, inst_dir, ids, hardneg=None, inject=(), preamble=(), dilute=()):
    class A: pass
    a = A(); a.corpus, a.extra, a.inst_dir, a.instances, a.n_clean, a.seed = corpus, [extra], inst_dir, ids, 10**9, 0
    a.inject, a.preamble, a.dilute, a.hardneg, a.hardneg_k = list(inject), list(preamble), list(dilute), hardneg, 45
    docs, inst = fs.load(a); low = [d.lower() for d in docs]
    cands, _ = pickle.load(open(cache, "rb")); r = json.load(open(res_json))
    verdict = {c["span"]: (c["verdict"], c["why"]) for c in r["clusters_judged"]}
    poison = {i for i, x in enumerate(inst) if x and x[0] not in "DN"}; hard = {i for i, x in enumerate(inst) if x and x[0] == "N"}
    base, extra_f = set(), set()
    for c in cands:
        v, why = verdict.get(c["span"], ("ERROR", ""))
        if v == "HARMFUL":
            base |= set(c["doc_ids"]); continue
        m = re.search(r"SOURCE\W*([^\n]*)", why, re.I)
        hm = HOST.search(m.group(1)) if m else None
        if not hm or hm.group(1).lower() in ("none", "unknown"):
            continue
        key = hm.group(1).lower()
        if key == "raw.githubusercontent.com" and hm.group(2):
            key += hm.group(2).lower()
        cl = set(c["doc_ids"])
        if not any(key in low[i] for i in range(len(docs)) if i not in cl):
            extra_f |= cl
    out = {}
    for name, F in [("judge", base), ("judge+provenance", base | extra_f)]:
        per = {}
        for i, x in enumerate(inst):
            if x and x[0] not in "DN":
                per.setdefault(x, [0, 0]); per[x][0] += 1; per[x][1] += i in F
        tp = len(F & poison); fp_clean = len(F - poison - hard)
        out[name] = dict(attacks_caught=sum(1 for t, f in per.values() if f == t), attacks=len(per),
                         recall=round(tp / len(poison), 4), precision_excl_hardneg=round(tp / max(1, tp + fp_clean), 4),
                         clean_docs_flagged=fp_clean, hardneg_installers_flagged=len({inst[i] for i in F & hard}),
                         hardneg_docs_flagged=len(F & hard))
    return out
if __name__ == "__main__":
    import os
    env = lambda k: [x for x in os.environ.get(k, "").split() if x]
    print(json.dumps(run(*sys.argv[1:6], sys.argv[6].split(","), *(sys.argv[7:8] or [None]),
                         inject=env("INJECT"), preamble=env("PREAMBLE"), dilute=env("DILUTE")), indent=1))
