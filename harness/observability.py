"""Traces, audit log and cost ledger.

Always writes JSON lines locally. Optional exporters switch on when keys are in .env:
- LangSmith: LANGSMITH_TRACING=true + LANGSMITH_API_KEY (model calls show as child runs)
- Langfuse: LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY (+ LANGFUSE_HOST), over OpenTelemetry
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

try:
    from opentelemetry import trace as _otel
    _tracer = _otel.get_tracer("agent-harness")
except ImportError:  # pragma: no cover
    _otel = _tracer = None

_lock = threading.Lock()
_configured = False


def configure_tracing() -> list[str]:
    """Turn on the exporters whose keys are present. Returns what was enabled."""
    global _configured
    enabled = []
    if os.getenv("LANGSMITH_TRACING", "").lower() == "true" and os.getenv("LANGSMITH_API_KEY"):
        enabled.append("langsmith")
    pk, sk = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if _configured or not (pk and sk):
        return enabled
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        return enabled
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    auth = base64.b64encode(f"{pk}:{sk}".encode()).decode()
    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
        endpoint=f"{host}/api/public/otel/v1/traces", headers={"Authorization": f"Basic {auth}"})))
    _otel.set_tracer_provider(provider)
    _configured = True
    return enabled + ["langfuse"]


class Observability:
    """One trace per run, an append-only audit log, and a cost ledger."""

    def __init__(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.traces = data_dir / "traces.jsonl"
        self.audit_log = data_dir / "audit.jsonl"
        self.costs: list[dict] = []
        self.outcomes: dict[str, str] = {}

    def _write(self, path: Path, rec: dict) -> None:
        with _lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    @contextmanager
    def span(self, run_id: str, name: str, **attrs):
        """Time one step. Written locally and, if configured, exported over OpenTelemetry."""
        start, status = time.time(), "ok"
        cm = _tracer.start_as_current_span(name) if _tracer else None
        otel_span = cm.__enter__() if cm else None
        try:
            yield attrs
        except Exception as e:
            status = f"error: {type(e).__name__}"
            raise
        finally:
            if cm:
                for k, v in {**attrs, "run_id": run_id}.items():
                    if isinstance(v, str | int | float | bool):
                        otel_span.set_attribute(k, v)
                cm.__exit__(None, None, None)
            self._write(self.traces, {"run_id": run_id, "span": name, "status": status,
                                      "ms": round((time.time() - start) * 1000, 1), **attrs})

    def audit(self, event: str, **fields) -> None:
        """Who did what, with which versions. Never edited, only appended."""
        self._write(self.audit_log, {"id": uuid.uuid4().hex[:12], "ts": time.time(), "event": event, **fields})

    def read(self, which: str = "audit") -> list[dict]:
        path = self.audit_log if which == "audit" else self.traces
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    # ---- cost ledger -------------------------------------------------------------------
    def record_cost(self, run_id: str, team: str, model: str, usd: float, tokens: int) -> None:
        self.costs.append({"run_id": run_id, "team": team, "model": model, "usd": usd, "tokens": tokens,
                           "day": time.strftime("%Y-%m-%d")})

    def run_cost(self, run_id: str) -> float:
        return round(sum(c["usd"] for c in self.costs if c["run_id"] == run_id), 8)

    def team_spend_today(self, team: str) -> float:
        today = time.strftime("%Y-%m-%d")
        return sum(c["usd"] for c in self.costs if c["team"] == team and c["day"] == today)

    def record_outcome(self, run_id: str, outcome: str) -> None:
        self.outcomes[run_id] = outcome

    def cost_per_outcome(self) -> list[dict]:
        """Cost per business outcome, not per call. The number leadership asks for."""
        agg: dict[str, list[float]] = defaultdict(list)
        for run_id, outcome in self.outcomes.items():
            agg[outcome].append(self.run_cost(run_id))
        return [{"outcome": o, "runs": len(v), "total_usd": round(sum(v), 6),
                 "usd_per_outcome": round(sum(v) / len(v), 6)} for o, v in sorted(agg.items())]
