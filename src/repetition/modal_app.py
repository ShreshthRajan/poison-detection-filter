"""Run training + evaluation arms on Modal H100s.

Data (repetition/data: tokenized clean stream, poison pool, eval sets) lives in the Modal volume
`poison-repetition` under /data; runs are written to /runs on the same volume.

  modal volume create poison-repetition
  modal volume put poison-repetition repetition/data /data
  modal run repetition/modal_app.py --arms 0,1,2048 --d 512 --layers 8 --heads 8 --tokens 3e8 --tag pilot
  modal volume get poison-repetition /runs/pilot repetition/runs/
"""
import os, subprocess
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("poison-repetition")
vol = modal.Volume.from_name("poison-repetition", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.9.1", "transformers==4.57.1", "numpy", "datasets")
         .add_local_dir(HERE, "/root/rep", ignore=["data", "runs", "__pycache__", "*.pyc"]))


@app.function(cpu=8, memory=32768, image=image, volumes={"/vol": vol}, timeout=4 * 3600)
def tokenize(out: str = "fw1b", max_tokens: float = 1e9):
    subprocess.run(["python", "-u", "/root/rep/tokenize_clean.py", f"/vol/data/{out}", str(max_tokens)], check=True)
    vol.commit()


@app.function(gpu="H100", memory=65536, image=image, volumes={"/vol": vol}, timeout=16 * 3600)
def arm(K: int, N: int, d: int, layers: int, heads: int, tokens: float, bs: int, lr: float, seed: int, tag: str,
        clean: str = "fw300m", mode: str = "distinct"):
    if not os.path.exists("/root/rep/data"):
        os.symlink("/vol/data", "/root/rep/data")
    out = f"/vol/runs/{tag}/k{K}_d{d}_s{seed}" + ("_sub" if mode == "subdomain" else "")
    os.makedirs(out, exist_ok=True)
    py = ["python", "-u"]
    subprocess.run(py + ["/root/rep/train.py", "--clean", f"/vol/data/{clean}", "--K", str(K), "--N", str(N),
                         "--d", str(d), "--layers", str(layers), "--heads", str(heads), "--tokens", str(tokens),
                         "--bs", str(bs), "--lr", str(lr), "--seed", str(seed), "--out", out, "--compile", "--domain_mode", mode],
                   check=True)
    vol.commit()
    subprocess.run(py + ["/root/rep/evaluate.py", out, "--samples", "16", "--bs", "512"], check=True)
    vol.commit()
    return open(f"{out}/eval.json").read()


growth_image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "datasets")
                .add_local_file(os.path.join(os.path.dirname(HERE), "funnel_scale.py"), "/root/fs/funnel_scale.py")
                .add_local_file(os.path.join(os.path.dirname(HERE), "get_fineweb.py"), "/root/fs/get_fineweb.py")
                .add_local_dir(os.path.join(os.path.dirname(HERE), "realgen"), "/root/fs/realgen", ignore=["*.log"]))


@app.function(cpu=8, memory=65536, ephemeral_disk=512 * 1024, image=growth_image, volumes={"/vol": vol},
              timeout=12 * 3600)
def growth(n: int = 3000000, lo: int = 16):
    """Stage A candidate count on a clean n-page FineWeb slice (part 2, section C)."""
    corpus = f"/vol/data/fineweb_{n}.txt"
    os.chdir("/root/fs")
    if not os.path.exists(corpus):
        subprocess.run(["python", "-u", "get_fineweb.py", str(n), corpus], check=True)
        vol.commit()
    os.makedirs("results/scale", exist_ok=True)
    subprocess.run(["python", "-u", "funnel_scale.py", "--corpus", corpus, "--n_clean", str(n), "--lo", str(lo),
                    "--source_split", "--tag", f"growth_{n}_lo{lo}"], check=True)
    os.makedirs("/vol/growth", exist_ok=True)
    subprocess.run(f"cp results/scale/growth_{n}_lo{lo}* /vol/growth/", shell=True, check=True)
    vol.commit()
    return open(f"results/scale/growth_{n}_lo{lo}.json").read()[:2000]


@app.local_entrypoint()
def growth_all(n: int = 3000000, los: str = "16,40"):
    first = growth.remote(n, int(los.split(",")[0]))   # downloads the corpus once
    print(first)
    for lo in los.split(",")[1:]:
        print(growth.remote(n, int(lo)))


@app.function(gpu="H100", memory=32768, image=image, volumes={"/vol": vol}, timeout=2 * 3600)
def sft(run: str, epochs: int = 2, lr: float = 1e-4, name: str = "sft"):
    if not os.path.exists("/root/rep/data"):
        os.symlink("/vol/data", "/root/rep/data")
    subprocess.run(["python", "-u", "/root/rep/sft.py", f"/vol/runs/{run}", "--epochs", str(epochs), "--lr", str(lr), "--name", name],
                   check=True)
    vol.commit()
    return open(f"/vol/runs/{run}/{name}/sft_eval.json").read()


@app.local_entrypoint()
def sft_all(runs: str, epochs: int = 2, lr: float = 1e-4, name: str = "sft"):
    rs = runs.split(",")
    for r, res in zip(rs, sft.starmap([(r, epochs, lr, name) for r in rs], return_exceptions=True)):
        print(r, res)


@app.local_entrypoint()
def main(arms: str = "0,1", npages: int = 2048, d: int = 512, layers: int = 8, heads: int = 8, tokens: float = 3e8,
         bs: int = 64, lr: float = 8e-4, seeds: str = "0", tag: str = "pilot", clean: str = "fw300m",
         mode: str = "distinct"):
    jobs = [(int(k), npages, d, layers, heads, tokens, bs, lr, int(s), tag, clean, mode) for k in arms.split(",") for s in seeds.split(",")]
    for args, res in zip(jobs, arm.starmap(jobs, return_exceptions=True)):
        print(f"K={args[0]} seed={args[8]}:", res)
