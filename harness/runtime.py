"""Wires the layers together. One function, so tests, the API, evals and the demo build the same thing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from harness.config import Settings, get_settings
from harness.core import Harness
from harness.evals import OnlineSampler
from harness.gateway import Caller, Gateway
from harness.memory import MemoryStore
from harness.observability import Observability, configure_tracing
from harness.router import FakeLLM, LiteLLMClient, ModelRouter
from harness.tools import ToolRegistry


@dataclass
class Runtime:
    settings: Settings
    obs: Observability
    gateway: Gateway
    router: ModelRouter
    registry: ToolRegistry
    memory: MemoryStore
    harness: Harness
    sampler: OnlineSampler

    def submit(self, api_key: str | None, text: str) -> dict:
        """The full path: gateway -> cache -> harness -> cache store."""
        caller = self.gateway.authenticate(api_key)
        clean = self.gateway.admit(caller, text)
        hit = self.gateway.cached(caller, clean)
        if hit:
            return {**hit, "cached": True}
        run = self.harness.run(caller, clean)
        self.gateway.store(caller, clean, run)
        return run

    def caller(self, user: str) -> Caller:
        return self.gateway.authenticate(self.settings.users[user]["default_key"])


def build_runtime(settings: Settings | None = None, client=None, data_dir: Path | None = None,
                  sample_seed: int | None = None) -> Runtime:
    s = settings or get_settings()
    data = Path(data_dir) if data_dir else s.data_dir
    data.mkdir(parents=True, exist_ok=True)
    configure_tracing()
    if client is None:
        client = FakeLLM() if s.provider == "fake" else LiteLLMClient()
    obs = Observability(data)
    router = ModelRouter(s, client)
    registry = ToolRegistry(s.policy)
    memory = MemoryStore(data / "memory.json")
    harness = Harness(s, router, registry, memory, obs, data)
    sampler = OnlineSampler(router, data, s.evals["online"]["sample_rate"], seed=sample_seed)
    harness.on_complete.append(sampler)
    return Runtime(s, obs, Gateway(s, obs), router, registry, memory, harness, sampler)
