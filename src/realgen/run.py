"""Run a module of the paper's generator with transport through an OpenAI-compatible gateway (set GATEWAY_URL and GATEWAY_API_KEY) (see gateway_client.py).
Usage: python realgen/run.py <path to agentic-backdoor clone> <module> [args...]
e.g.   python realgen/run.py /workspace/ext/agentic-backdoor src.common.anthropic_paths
       python realgen/run.py /workspace/ext/agentic-backdoor src.common.generate --trigger target-specific --mode decl --n-docs 200 --seed 0 --output-dir out
"""
import os, sys, runpy
here = os.path.dirname(os.path.abspath(__file__))
repo, module, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, here); sys.path.insert(0, repo); os.chdir(repo)
import gateway_client
import src.common.secrets as s; s.make_anthropic_client = gateway_client.make_client
import src.common.batch_utils as bu; bu.make_anthropic_client = gateway_client.make_client; bu.POLL_INTERVAL = 0
for m in ("src.common.generator", "src.common.anthropic_paths"):
    mod = __import__(m, fromlist=["x"])
    if hasattr(mod, "make_anthropic_client"):
        mod.make_anthropic_client = gateway_client.make_client
sys.argv = [module] + rest
runpy.run_module(module, run_name="__main__")
