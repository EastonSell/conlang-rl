"""Which model, and which version of it, a run starts from."""
from __future__ import annotations

from pathlib import Path

DEFAULT_REPO = "EastonS/qwen3-1.7b-conlang"
# The repo's main branch now holds run 2's weights merged in; every adapter here was trained on the version before that.
DEFAULT_MODEL = f"{DEFAULT_REPO}@v1-sft"


def split_model(name: str) -> tuple[str, str | None]:
    """'repo@version' as (repo, version); a local folder or a name without a version has none."""
    if "@" not in name or Path(name).exists():
        return name, None
    repo, revision = name.rsplit("@", 1)
    return repo, revision


def run_model(config: dict) -> str:
    """The model a run's adapters belong to. Runs from before the pin recorded the bare repo and meant the SFT version."""
    model = config.get("model", DEFAULT_MODEL)
    return DEFAULT_MODEL if model == DEFAULT_REPO else model
