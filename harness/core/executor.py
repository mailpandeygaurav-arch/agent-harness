"""Executor: commits validated actions safely.

- idempotency key per action, so a retry never double-writes
- timeout -> state UNKNOWN -> reconcile (look the key up) before any retry
- version check at commit: if the record changed since the agent read it, the write fails
- every write is recorded with how to undo it
"""
from __future__ import annotations

import hashlib
import json

from harness.tools.systems import ConflictError


def idempotency_key(run_id: str, step: int, tool: str, args: dict) -> str:
    raw = f"{run_id}|{step}|{tool}|{json.dumps(args, sort_keys=True)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


class Executor:
    def __init__(self, registry, obs) -> None:
        self.registry, self.obs = registry, obs

    def _reconcile(self, key: str) -> dict | None:
        """Did the write land before the timeout? Ask the system of record, don't guess."""
        return self.registry.crm.by_key.get(key) or self.registry.outbox.by_key.get(key)

    def execute(self, run_id: str, step: int, tool_name: str, args: dict, token) -> dict:
        """Returns the observation the agent sees. Errors come back as data, not exceptions."""
        tool = self.registry.get(tool_name)
        key = idempotency_key(run_id, step, tool_name, args)
        try:
            result = tool.run(token, args, key)
        except TimeoutError:
            result = self._reconcile(key)
            self.obs.audit("unknown_state", run_id=run_id, tool=tool_name, key=key, found=result is not None)
            if result is None:
                try:
                    result = tool.run(token, args, key)   # safe to retry: same key
                except Exception as e:  # noqa: BLE001
                    return {"error": f"{tool_name} failed after retry: {e}"}
        except ConflictError as e:
            return {"error": f"stale record: {e}. Re-read before writing."}
        except (PermissionError, LookupError) as e:
            return {"error": str(e)}
        if tool.kind == "write":
            self.obs.audit("write", run_id=run_id, user=token.user, tool=tool_name, args=args,
                           result=result, key=key, token_id=token.token_id)
        return result
