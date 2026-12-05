"""Tests always use the fake model: no keys, no network, deterministic."""
import json
import os

os.environ["AGENTIC_LLM_PROVIDER"] = "fake"

import pytest  # noqa: E402

from harness.router import LLMResponse  # noqa: E402
from harness.runtime import build_runtime  # noqa: E402


@pytest.fixture
def rt(tmp_path):
    return build_runtime(data_dir=tmp_path, sample_seed=1)


class Scripted:
    """A model that says exactly what the test tells it to. Used to play a misbehaving model."""

    def __init__(self, steps):
        self.steps, self.calls = list(steps), []

    def complete(self, model, system, prompt, role, tools=None):
        self.calls.append({"model": model, "role": role, "prompt": prompt})
        if role == "judge":
            return LLMResponse("PASS", model, 1, 1)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        text = step if isinstance(step, str) else json.dumps(step)
        return LLMResponse(text, model, 100, 20)


@pytest.fixture
def scripted(tmp_path):
    def make(steps):
        return build_runtime(client=Scripted(steps), data_dir=tmp_path, sample_seed=1)
    return make
