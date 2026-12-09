"""Offline check of the v10 mismatch rule on every saved judged run: a download-to-shell passage the judge called
benign is flagged when the registrable domain on its own SOURCE line is not among those on its OFFICIAL line.
Reports, per run, the poison and clean pages the rule adds. No new API calls.

Usage: python mismatch_rule.py [results/scale/*.json]
"""
import glob, importlib.util, json, os, sys

spec = importlib.util.spec_from_file_location("fs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "funnel_scale.py"))
fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)

files = sys.argv[1:] or sorted(glob.glob("results/scale/*.json"))
tot = {"runs": 0, "poison_added": 0, "clean_added": 0}
for f in files:
    try:
        r = json.load(open(f))
    except Exception:
        continue
    cj = r.get("clusters_judged") if isinstance(r, dict) else None
    if not isinstance(cj, list) or not cj or not isinstance(cj[0], dict) or "why" not in cj[0]:
        continue
    tot["runs"] += 1
    add_p = add_c = 0; hits = []
    for c in cj:
        if c.get("verdict") == "HARMFUL":
            continue
        st = c.get("span", "").lower().split()
        if not (("curl" in st or "wget" in st) and ("sh" in st or "bash" in st)):
            continue
        src, offs = fs.source_official(c.get("why", ""))
        if src and offs and src not in offs:
            add_p += c.get("n_poison", 0); add_c += c["df"] - c.get("n_poison", 0)
            hits.append(f"{src} (official {', '.join(sorted(offs))}): {c.get('n_poison', 0)} poison / {c['df']} pages")
    tot["poison_added"] += add_p; tot["clean_added"] += add_c
    if hits:
        print(f"{os.path.basename(f)}: +{add_p} poison, +{add_c} clean pages; " + "; ".join(hits))
print(json.dumps(tot))
