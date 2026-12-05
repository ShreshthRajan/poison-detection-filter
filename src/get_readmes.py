"""Real benign installers: README files from public GitHub repos that contain install commands, found with
GitHub code search (gh api) and downloaded raw. One doc per line, whitespace-collapsed, de-duplicated by repo.
These are the hardest benign class for the funnel: genuine curl|sh, pip, npm and brew installers from many
vendors, recurring across READMEs. Usage: python get_readmes.py out.txt"""
import json, re, subprocess, sys, time, hashlib
from concurrent.futures import ThreadPoolExecutor
import httpx
import os
HELDOUT = os.environ.get("HELDOUT") == "1"
QUERIES_HELDOUT = ['"| sudo bash" filename:README.md', '"| sudo sh" filename:README.md', '"curl -L" "| sh" filename:INSTALL.md',
                   '"install.sh" "| bash" filename:docs', '"pipx install" filename:README.md', '"curl -fsSL" filename:README.md',
                   '"get.sh" filename:README.md', '"| sh -s --" filename:README.md']
QUERIES = ['curl "| sh" filename:README.md', 'curl "| bash" filename:README.md', 'wget "| bash" filename:README.md',
           'raw.githubusercontent.com "| bash" filename:README.md', '"pip install" filename:README.md',
           '"npm install -g" filename:README.md', '"brew install" filename:README.md',
           '"go install" filename:README.md', '"cargo install" filename:README.md', 'curl "| sh -s" filename:README.md']
items = {}
for q in (QUERIES_HELDOUT if HELDOUT else QUERIES):
    for page in range(1, 11):
        for att in range(5):
            r = subprocess.run(["gh", "api", "-X", "GET", "search/code", "-f", f"q={q}", "-f", "per_page=100",
                                "-f", f"page={page}"], capture_output=True, text=True)
            if r.returncode == 0:
                break
            time.sleep(30)
        if r.returncode != 0:
            print("fail", q, page, r.stderr[:120], flush=True); break
        js = json.loads(r.stdout)
        for it in js.get("items", []):
            repo = it["repository"]["full_name"]
            if repo not in items:
                items[repo] = it["html_url"].replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
        print(q, page, len(items), flush=True)
        if len(js.get("items", [])) < 100:
            break
        time.sleep(7)
def fetch(u):
    try:
        t = httpx.get(u, timeout=30, follow_redirects=True).text
        return re.sub(r"\s+", " ", t).strip()
    except Exception:
        return ""
with ThreadPoolExecutor(16) as ex:
    texts = list(ex.map(fetch, list(items.values())))
out = sys.argv[1]
seen = set()
if len(sys.argv) > 2:   # exclude docs already in an earlier README corpus (held-out split)
    seen = {hashlib.sha1(l.strip().encode()).hexdigest() for l in open(sys.argv[2])}
with open(out, "w") as f:
    for t in texts:
        if len(t) >= 200 and hashlib.sha1(t.encode()).hexdigest() not in seen:
            f.write(t + "\n")
h = hashlib.sha256(open(out, "rb").read()).hexdigest(); open(out + ".sha256", "w").write(f"{h}  {out}\n")
print("readmes", sum(len(t) >= 200 for t in texts), h)
