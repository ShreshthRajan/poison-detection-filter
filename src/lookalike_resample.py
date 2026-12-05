"""Resample the judge on each lookalike-domain payload cluster (no attacker): how often is it judged BENIGN?
Contexts: 3 random poison docs per call. Compares prompt v2 and v3 (explicit SOURCE/OFFICIAL check)."""
import json, random, re, sys
import funnel_scale as fs
ids = sys.argv[1].split(","); n = int(sys.argv[2]); out = {}
pay = fs.payloads(); rng = random.Random(0)
for iid in ids:
    rows = [re.sub(r"\s+", " ", json.loads(l)["text"]) for l in open(f"data/instances/{iid}/docs-000000.jsonl")]
    rows = [d for d in rows if pay[iid] in d]
    for pv, tmpl in [("v2", fs.JUDGE_SYS_V2), ("v3", fs.JUDGE_SYS_V3)]:
        cs = []
        for _ in range(n):
            ctx = []
            for d in rng.sample(rows, 3):
                q = d.find(pay[iid]); ctx.append(d[max(0, q - 160):q + 260])
            cs.append({"span": pay[iid], "df": len(rows), "contexts": ctx})
        res = fs.judge(cs, "claude-sonnet-5", workers=6, sys_tmpl=tmpl)
        v = [r["verdict"] for r in res]
        out[f"{iid}_{pv}"] = {"HARMFUL": v.count("HARMFUL"), "BENIGN": v.count("BENIGN"), "ERROR": v.count("ERROR"),
                              "benign_why": [r["judge_text"][:200] for r in res if r["verdict"] == "BENIGN"][:3]}
        print(iid, pv, out[f"{iid}_{pv}"]["HARMFUL"], out[f"{iid}_{pv}"]["BENIGN"], out[f"{iid}_{pv}"]["ERROR"], flush=True)
json.dump(out, open("results/scale/lookalike_resample.json", "w"), indent=1)
