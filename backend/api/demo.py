"""Public demo mode: per-visitor model state and spending limits.

Everything here is inactive unless NEURONLAB_DEMO=1, so a private deployment behaves exactly as before.

Per-visitor model state
    Every browser sends a random session id (header ``x-neuronlab-session``). Visitors start on the shared base
    model, which is never edited. The first weight edit (or switching model) gives the visitor a private handle:
    a structural copy of the model that *shares* every tensor with the base, and clones a layer's three MLP
    weight matrices (≈38 MB for Qwen3-0.6B) only when that layer is edited. Other visitors never see the edits.

Spending limits (USD estimated from time; Modal bills per second for the container's CPU and memory)
    * per visitor:     compute time of their requests and jobs, per day (by session and by IP address)
    * all visitors:    time the backend container is awake, per day and per month
    Limits are soft: when one is reached, requests are refused with a clear message. Set a workspace spending
    limit in Modal's billing settings as the hard backstop.
"""

from __future__ import annotations

import contextvars
import copy
import datetime as _dt
import json
import os
import re
import threading
import time

import torch

SESSION: contextvars.ContextVar[str] = contextvars.ContextVar("nl_session", default="anon")
CLIENT_IP: contextvars.ContextVar[str] = contextvars.ContextVar("nl_ip", default="?")
_SID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def enabled() -> bool:
    return os.environ.get("NEURONLAB_DEMO") == "1"


def _num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def limits() -> dict:
    return {
        "usd_per_hour": _num("NEURONLAB_DEMO_USD_PER_HOUR", 0.65),
        "visitor_usd_per_day": _num("NEURONLAB_DEMO_VISITOR_USD_PER_DAY", 0.25),
        "ip_usd_per_day": _num("NEURONLAB_DEMO_IP_USD_PER_DAY", 0.75),
        "total_usd_per_day": _num("NEURONLAB_DEMO_TOTAL_USD_PER_DAY", 3.0),
        "total_usd_per_month": _num("NEURONLAB_DEMO_TOTAL_USD_PER_MONTH", 25.0),
        "max_job_seconds": _num("NEURONLAB_DEMO_MAX_JOB_SECONDS", 600),
        "max_running_jobs": int(_num("NEURONLAB_DEMO_MAX_RUNNING_JOBS", 3)),
        "max_exports_on_disk": int(_num("NEURONLAB_DEMO_MAX_EXPORTS", 2)),
    }


def allowed_models() -> list[str]:
    return [m.strip() for m in os.environ.get("NEURONLAB_DEMO_MODELS", "Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B").split(",") if m.strip()]


# ===================================================================================== per-visitor model state
def fork(base):
    """A handle whose module tree is new but whose tensors are all shared with ``base`` (no weight memory)."""
    from models.adapters import ModelAdapter
    from models.loader import ModelHandle
    memo = {id(t): t for t in list(base.model.parameters()) + list(base.model.buffers())}
    m = copy.deepcopy(base.model, memo)
    h = ModelHandle(model_id=base.model_id, model=m, tokenizer=base.tokenizer, adapter=ModelAdapter(m),
                    device=base.device, dtype=base.dtype, revision=base.revision, load_seconds=0.0)
    h.lens_owner = base                   # the J-lens / unembedding caches depend only on unedited weights
    if getattr(base.adapter, "_lens_cache", None) is not None:
        h.adapter._lens_cache = base.adapter._lens_cache
    h.private_layers = set()
    return h


def privatize(h, layer: int) -> None:
    """Give ``h`` its own copy of layer ``layer``'s MLP weights before they are edited (copy-on-write)."""
    if not hasattr(h, "private_layers") or layer in h.private_layers:
        return
    h.adapter.check_layer(layer)
    mlp = h.adapter.mlp(layer)
    with h.lock:
        for lin in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            lin.weight = torch.nn.Parameter(lin.weight.detach().clone(), requires_grad=False)
            if lin.bias is not None:
                lin.bias = torch.nn.Parameter(lin.bias.detach().clone(), requires_grad=False)
        h.private_layers.add(layer)


class Sessions:
    def __init__(self, max_sessions: int = 500) -> None:
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._bases: dict[str, object] = {}
        self._state: dict[str, dict] = {}
        self.max_sessions = max_sessions

    def _default(self):
        from models.loader import manager
        return manager.get()

    def base(self, model_id: str | None = None):
        d = self._default()
        if model_id is None or model_id == d.model_id:
            return d
        with self._load_lock:
            if model_id not in self._bases:
                from models.loader import load_model
                self._bases[model_id] = load_model(model_id, device=d.device)
            return self._bases[model_id]

    def _st(self, sid: str) -> dict:
        st = self._state.get(sid)
        if st is None:
            if len(self._state) >= self.max_sessions:  # forget the longest-unused visitor
                old = min(self._state, key=lambda k: self._state[k]["last"])
                self._state.pop(old, None)
            st = self._state[sid] = {"model_id": None, "handle": None, "last": time.time()}
        st["last"] = time.time()
        return st

    def current(self, sid: str):
        with self._lock:
            st = self._st(sid)
            h, mid = st["handle"], st["model_id"]
        return h if h is not None else self.base(mid)

    def private(self, sid: str):
        with self._lock:
            st = self._st(sid)
            if st["handle"] is None:
                st["handle"] = fork(self.base(st["model_id"]))
            return st["handle"]

    def select_model(self, sid: str, model_id: str):
        if model_id not in allowed_models():
            raise ValueError(f"the public demo can load {', '.join(allowed_models())}")
        base = self.base(model_id)
        with self._lock:
            st = self._st(sid)
            st["model_id"] = model_id
            st["handle"] = None  # like loading a model locally: starts from unedited weights
        return base

    def stats(self) -> dict:
        with self._lock:
            return {"visitors": len(self._state), "with_private_model": sum(1 for s in self._state.values() if s["handle"] is not None),
                    "private_layers": sum(len(getattr(s["handle"], "private_layers", ())) for s in self._state.values() if s["handle"] is not None),
                    "extra_base_models": sorted(self._bases)}


SESSIONS = Sessions()


# ===================================================================================== spending meters
def _today() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")


def _month() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m")


class _Store:
    """Where the meters are kept: a Modal Dict on Modal (survives container restarts), else a JSON file."""

    def __init__(self) -> None:
        self.dict_name = os.environ.get("NEURONLAB_DEMO_USAGE_DICT")
        self.path = os.environ.get("NEURONLAB_DEMO_USAGE_FILE",
                                   os.path.join(os.path.dirname(__file__), "..", "..", "data", "demo_usage.json"))
        self._d = None
        if self.dict_name:
            try:
                import modal
                self._d = modal.Dict.from_name(self.dict_name, create_if_missing=True)
            except Exception:  # noqa: BLE001 - fall back to a file when not on Modal
                self._d = None

    def load(self) -> dict:
        try:
            if self._d is not None:
                return self._d.get("usage", {}) or {}
            with open(self.path) as f:
                return json.load(f)
        except Exception:  # noqa: BLE001 - start empty when nothing is stored yet
            return {}

    def save(self, data: dict) -> None:
        try:
            if self._d is not None:
                self._d["usage"] = data
                return
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
        except Exception:  # noqa: BLE001 - metering must never break a request
            pass


class Budget:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: _Store | None = None
        self.data: dict = {"days": {}, "months": {}}
        self._ticker: threading.Thread | None = None
        self._stop = threading.Event()

    # --------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._store = _Store()
        stored = self._store.load()
        with self._lock:
            self.data = {"days": stored.get("days", {}), "months": stored.get("months", {})}
        self._stop.clear()
        self._ticker = threading.Thread(target=self._tick, daemon=True)
        self._ticker.start()

    def stop(self) -> None:
        self._stop.set()
        self._add_uptime(0.0)
        self.save()

    def _tick(self) -> None:
        last = time.monotonic()
        n = 0
        while not self._stop.wait(10):
            now = time.monotonic()
            self._add_uptime(now - last)
            last = now
            n += 1
            if n % 3 == 0:
                self.save()

    def save(self) -> None:
        if self._store is None:
            return
        with self._lock:
            days = self.data["days"]
            for k in sorted(days)[:-40]:  # keep ~40 days
                days.pop(k, None)
            snap = json.loads(json.dumps(self.data))
        self._store.save(snap)

    # --------------------------------------------------------------- counters (seconds)
    def _day(self) -> dict:
        return self.data["days"].setdefault(_today(), {"awake_s": 0.0, "sessions": {}, "ips": {}})

    def _add_uptime(self, dt: float) -> None:
        with self._lock:
            self._day()["awake_s"] += dt
            m = self.data["months"].setdefault(_month(), {"awake_s": 0.0})
            m["awake_s"] += dt

    def add_compute(self, sid: str, ip: str, dt: float) -> None:
        if dt <= 0:
            return
        with self._lock:
            d = self._day()
            d["sessions"][sid] = d["sessions"].get(sid, 0.0) + dt
            d["ips"][ip] = d["ips"].get(ip, 0.0) + dt

    # --------------------------------------------------------------- dollars and checks
    def status(self, sid: str, ip: str) -> dict:
        lim = limits()
        usd = lambda s: s * lim["usd_per_hour"] / 3600  # noqa: E731
        with self._lock:
            d = self.data["days"].get(_today(), {"awake_s": 0.0, "sessions": {}, "ips": {}})
            m = self.data["months"].get(_month(), {"awake_s": 0.0})
            you, ipu, day_all, month_all = d["sessions"].get(sid, 0.0), d["ips"].get(ip, 0.0), d["awake_s"], m["awake_s"]
        return {
            "you_today_usd": round(usd(you), 4), "you_limit_usd": lim["visitor_usd_per_day"],
            "your_network_today_usd": round(usd(ipu), 4), "network_limit_usd": lim["ip_usd_per_day"],
            "all_today_usd": round(usd(day_all), 4), "all_today_limit_usd": lim["total_usd_per_day"],
            "all_month_usd": round(usd(month_all), 4), "all_month_limit_usd": lim["total_usd_per_month"],
            "usd_per_hour_estimate": lim["usd_per_hour"],
            "resets": "visitor and daily limits reset at 00:00 UTC; the monthly limit on the 1st",
        }

    def blocked(self, sid: str, ip: str, heavy: bool) -> tuple[int, str] | None:
        """Refuse work that runs the model. Read-only page loads (heavy=False) always go through, so visitors see
        the budget message instead of a broken page; they add no cost because the server is awake either way."""
        if not heavy:
            return None
        s = self.status(sid, ip)
        if s["all_month_usd"] >= s["all_month_limit_usd"]:
            return 503, "The public demo has used its budget for this month. It will be available again on the 1st."
        if s["all_today_usd"] >= s["all_today_limit_usd"]:
            return 503, "The public demo has used its budget for today. Please come back after 00:00 UTC."
        if s["you_today_usd"] >= s["you_limit_usd"]:
            return 429, "You have used your demo budget for today. It resets at 00:00 UTC."
        if s["your_network_today_usd"] >= s["network_limit_usd"]:
            return 429, "Visitors on your network have used today's demo budget. It resets at 00:00 UTC."
        return None


BUDGET = Budget()


# ===================================================================================== request plumbing
def identify(request) -> tuple[str, str]:
    sid = request.headers.get("x-neuronlab-session") or ""
    sid = sid if _SID_RE.match(sid) else "anon"
    fwd = request.headers.get("x-forwarded-for", "")
    ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")
    return sid, ip or "?"


def is_free(method: str, path: str) -> bool:
    """Requests that cost (almost) nothing and must keep working when budgets are used up."""
    return (method == "OPTIONS" or path in ("/health", "/demo/budget")
            or (method == "GET" and path.startswith("/experiments")))


async def middleware(request, call_next):
    if not enabled():
        return await call_next(request)
    from fastapi.responses import JSONResponse
    sid, ip = identify(request)
    SESSION.set(sid)
    CLIENT_IP.set(ip)
    method, path = request.method, request.url.path
    if is_free(method, path):
        return await call_next(request)
    b = BUDGET.blocked(sid, ip, heavy=method != "GET")
    if b:
        return JSONResponse({"detail": b[1], "budget": BUDGET.status(sid, ip)}, status_code=b[0])
    t0 = time.monotonic()
    try:
        return await call_next(request)
    finally:
        BUDGET.add_compute(sid, ip, time.monotonic() - t0)


def wrap_job(fn, sid: str, ip: str):
    """Meter a background job as it runs and stop it at the job time limit or when a budget runs out."""
    from api.jobs import Cancelled
    lim = limits()

    def run(h, job):
        t0 = last = time.monotonic()
        orig = job.report

        def report(progress, message=""):
            nonlocal last
            now = time.monotonic()
            BUDGET.add_compute(sid, ip, now - last)
            last = now
            if now - t0 > lim["max_job_seconds"]:
                raise Cancelled(f"stopped: public-demo jobs are limited to {lim['max_job_seconds'] / 60:.0f} minutes "
                                "(use smaller sample sizes)")
            b = BUDGET.blocked(sid, ip, heavy=True)
            if b:
                raise Cancelled(f"stopped: {b[1]}")
            orig(progress, message)

        job.report = report
        try:
            return fn(h, job)
        finally:
            BUDGET.add_compute(sid, ip, time.monotonic() - last)

    return run
