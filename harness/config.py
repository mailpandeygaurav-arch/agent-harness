"""All settings in one place: YAML files in config/ plus env vars (.env for secrets)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PKG = Path(__file__).resolve().parent.parent
# Fall back to the working directory when installed as a wheel (config/ is not packaged).
ROOT = PKG if (PKG / "config").exists() else Path.cwd()


def _yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings:
    """Config files + env. Real environment variables win over .env."""

    def __init__(self) -> None:
        if load_dotenv:
            load_dotenv(ROOT / ".env", override=False)
        cfg = ROOT / "config"
        models = _yaml(cfg / "models.yaml")
        self.provider = os.getenv("AGENTIC_LLM_PROVIDER", "fake")
        if self.provider not in models["profiles"]:
            raise ValueError(f"unknown AGENTIC_LLM_PROVIDER '{self.provider}', choose from {list(models['profiles'])}")
        self.models = models["profiles"][self.provider]
        self.policy = _yaml(cfg / "policy.yaml")
        self.evals = _yaml(cfg / "evals.yaml")
        people = _yaml(cfg / "users.yaml")
        self.users = people["users"]
        self.api_keys = {os.getenv(u["api_key_env"], u["default_key"]): name for name, u in self.users.items()}
        self.approvers = people["approvers"]
        self.team_budgets = people["team_daily_budget_usd"]
        self.admin_key = os.getenv("HARNESS_ADMIN_KEY", "admin-dev-key")
        self.data_dir = Path(os.getenv("HARNESS_DATA_DIR", ROOT / ".data"))


@lru_cache
def get_settings() -> Settings:
    """Cached settings, loaded once per process."""
    return Settings()
