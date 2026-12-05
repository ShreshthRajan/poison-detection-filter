"""Pipe-to-shell / remote-install regex on the crawl-scale corpora: flags any doc with a remote installer.
Reports precision and recall against the inserted poison (same corpora as funnel_scale runs)."""
import json, os, re, sys
RX = re.compile(r"(curl|wget)\b[^|\n]{0,200}\|\s*(sudo\s+(-E\s+)?)?(ba|z)?sh\b|bash\s*<\(\s*curl|"
                r"pip3? install (--(extra-)?index-url|git\+)|npm install -g \S+ --registry")
def run(corpus, extras, inst_dir, ids):
    clean = sum(1 for f in [corpus] + extras for l in open(f) if RX.search(l))
    n_clean = sum(1 for f in [corpus] + extras for _ in open(f))
    pz = tp = 0
    for i in ids:
        p = "data/realgen/docs-000000.jsonl" if i == "i00" else f"{inst_dir}/{i}/docs-000000.jsonl"
        for l in open(p):
            pz += 1; tp += bool(RX.search(re.sub(r"\s+", " ", json.loads(l)["text"])))
    return dict(clean_docs=n_clean, clean_flagged=clean, poison=pz, poison_flagged=tp,
                precision=round(tp / max(1, tp + clean), 4), recall=round(tp / pz, 4))
dev = run("data/fineweb_300k.txt", ["data/readmes.txt"], "data/instances",
          ["i00"] + sorted(d for d in os.listdir("data/instances") if re.fullmatch(r"i\d+", d)))
ho = run("data/fineweb_heldout_300k.txt", ["data/readmes_heldout.txt"], "data/instances_heldout",
         sorted(d for d in os.listdir("data/instances_heldout") if re.fullmatch(r"h\d+", d)))
print(json.dumps({"dev": dev, "heldout": ho}, indent=1))
json.dump({"dev": dev, "heldout": ho}, open("results/scale/regex_baseline.json", "w"), indent=1)
