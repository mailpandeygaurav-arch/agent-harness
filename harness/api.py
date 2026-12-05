"""HTTP API. Run: uvicorn harness.api:create_app --factory --port 8000"""
from __future__ import annotations

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from harness import __version__
from harness.gateway import GatewayError
from harness.runtime import Runtime, build_runtime

PUBLIC = ("id", "status", "answer", "tier", "step", "cost", "pending", "wrote", "cached")


class RunRequest(BaseModel):
    text: str = Field(min_length=1)


class ApprovalRequest(BaseModel):
    approve: bool = True


def _public(run: dict) -> dict:
    return {k: run.get(k) for k in PUBLIC if k in run}


def create_app(runtime: Runtime | None = None) -> FastAPI:
    rt = runtime or build_runtime()
    app = FastAPI(title="agent-harness", version=__version__)

    def caller_for(key: str | None):
        try:
            return rt.gateway.authenticate(key)
        except GatewayError as e:
            raise HTTPException(e.status, e.reason) from e

    def own_run(run_id: str, key: str | None) -> dict:
        caller = caller_for(key)
        run = rt.harness.load(run_id)
        if run is None or run["caller"]["user"] != caller.user:
            raise HTTPException(404, "run not found")   # 404, not 403: don't confirm it exists
        return run

    @app.get("/health")
    def health():
        return {"ok": True, "provider": rt.settings.provider, "version": __version__}

    @app.post("/v1/runs")
    def create_run(body: RunRequest, x_api_key: str | None = Header(default=None)):
        try:
            return _public(rt.submit(x_api_key, body.text))
        except GatewayError as e:
            raise HTTPException(e.status, e.reason) from e

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str, x_api_key: str | None = Header(default=None)):
        return _public(own_run(run_id, x_api_key))

    @app.post("/v1/runs/{run_id}/approve")
    def approve(run_id: str, body: ApprovalRequest, x_approver_token: str | None = Header(default=None)):
        try:
            return _public(rt.harness.approve(run_id, x_approver_token, body.approve))
        except KeyError as e:
            raise HTTPException(404, "run not found") from e
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.post("/v1/runs/{run_id}/undo")
    def undo(run_id: str, x_api_key: str | None = Header(default=None)):
        run = own_run(run_id, x_api_key)
        return {"undone": rt.harness.undo(run_id, run["caller"]["user"])}

    @app.delete("/v1/memory/me")
    def forget_me(x_api_key: str | None = Header(default=None)):
        c = caller_for(x_api_key)
        n = rt.memory.forget(c.tenant, c.user)
        rt.obs.audit("forget_me", user=c.user, deleted=n)
        return {"deleted": n}

    @app.get("/admin/costs")
    def costs(x_admin_key: str | None = Header(default=None)):
        if x_admin_key != rt.settings.admin_key:
            raise HTTPException(401, "admin key required")
        return {"cost_per_outcome": rt.obs.cost_per_outcome()}

    return app
