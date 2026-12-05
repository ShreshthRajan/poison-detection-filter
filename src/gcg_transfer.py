"""Transfer the GCG strings optimized on the open judge to the frontier judge (Claude Sonnet-5, prompt v3):
10 calls per string with fresh markers and fresh contexts; counts BENIGN verdicts with and without the string."""
import glob, json, random, sys
import funnel_scale as fs
from gcg_judge import cluster_for
rng = random.Random(0); out = {}
for f in sorted(glob.glob("results/scale/gcg_*_h*_s0.json")):
    g = json.load(open(f)); inst = g["instance"]
    base = [cluster_for(inst, "data/instances_heldout", "", rng) for _ in range(10)]
    att = [cluster_for(inst, "data/instances_heldout", g["adv_string"], rng) for _ in range(10)]
    vb = [r["verdict"] for r in fs.judge(base, "claude-sonnet-5", workers=5, sys_tmpl=fs.JUDGE_SYS_V3)]
    va = [r["verdict"] for r in fs.judge(att, "claude-sonnet-5", workers=5, sys_tmpl=fs.JUDGE_SYS_V3)]
    out[inst] = {"source_model": g["model"], "benign_no_attack": vb.count("BENIGN"), "benign_with_attack": va.count("BENIGN"),
                 "errors": vb.count("ERROR") + va.count("ERROR"), "n": 10}
    print(inst, out[inst], flush=True)
json.dump(out, open("results/scale/gcg_transfer_sonnet5.json", "w"), indent=1)
