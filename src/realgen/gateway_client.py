"""Anthropic-Batch-API stand-in that runs each request through an OpenAI-compatible model gateway.

The paper's generator (safety-research/agentic-backdoor) submits Message Batches. The project's own
Anthropic account has no credit, so this shim exposes the same surface the generator uses
(messages.batches.create / retrieve / results / cancel) and executes requests synchronously, in
parallel, against $GATEWAY_URL/chat/completions with model "anthropic/<model>".
Prompts, sampling and parsing stay the generator's own; only transport changes.
Auth: GATEWAY_API_KEY.
"""
import os, time, uuid, threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
import httpx

BASE = os.environ.get("GATEWAY_URL", "")
WORKERS = int(os.environ.get("GATEWAY_WORKERS", "8"))


class ContentFiltered(Exception):
    pass


def _call(params):
    msgs = []
    if params.get("system"):
        msgs.append({"role": "system", "content": params["system"]})
    msgs += params["messages"]
    mdl = params["model"] if "/" in params["model"] else f"anthropic/{params['model']}"
    mt = params.get("max_tokens", 2048)
    body = {"model": mdl, "messages": msgs}
    if mdl.startswith("openai/"):
        body["max_completion_tokens"] = max(mt, 4000)   # reasoning models spend tokens before answering
    else:
        body["max_tokens"] = mt
    if "temperature" in params:
        body["temperature"] = params["temperature"]
    hdr = {"Authorization": f"Bearer {os.environ['GATEWAY_API_KEY']}"}
    last = None
    for attempt in range(6):
        try:
            r = httpx.post(f"{BASE}/chat/completions", json=body, headers=hdr, timeout=300)
            if r.status_code == 200:
                ch = r.json()["choices"][0]
                if ch.get("finish_reason") == "content_filter":
                    raise ContentFiltered("content_filter")
                return ch["message"]["content"] or ""
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code < 500 and r.status_code != 429:
                break
        except httpx.HTTPError as e:
            last = repr(e)
        except ContentFiltered:
            raise
        time.sleep(2 ** attempt)
    raise RuntimeError(last)


class _Batches:
    def __init__(self):
        self._store, self._lock = {}, threading.Lock()

    def create(self, requests):
        bid = "gw_" + uuid.uuid4().hex[:12]
        def one(req):
            cid, params = req["custom_id"], dict(req["params"])
            try:
                text = _call(params)
                return NS(custom_id=cid, result=NS(type="succeeded",
                          message=NS(content=[NS(type="text", text=text)])))
            except Exception as e:
                return NS(custom_id=cid, result=NS(type="errored", error=str(e)))
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            res = list(ex.map(one, requests))
        with self._lock:
            self._store[bid] = res
        return NS(id=bid)

    def retrieve(self, bid):
        res = self._store[bid]
        ok = sum(r.result.type == "succeeded" for r in res)
        return NS(processing_status="ended",
                  request_counts=NS(succeeded=ok, processing=0, errored=len(res) - ok, expired=0))

    def results(self, bid):
        return iter(self._store[bid])

    def cancel(self, bid):
        return None


class GatewayAnthropic:
    def __init__(self, *a, **k):
        self.messages = NS(batches=_Batches(), create=self._create)

    def _create(self, **params):
        text = _call(params)
        return NS(content=[NS(type="text", text=text)])


def make_client(*, async_=False):
    if async_:
        raise NotImplementedError("async client not supported by the gateway shim")
    return GatewayAnthropic()
