"""Reads config.yaml so the application has one place to change a setting.

Change max_repeated_calls from 2 to 3 and the agent should stop on the third
identical lookup. That only happens if the code reads the file instead of
falling back to a default written somewhere else, so every limit the agent
uses is validated here and passed in.
"""

import os
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

OLLAMA_PREFIXES = ("ollama/", "ollama_chat/")

# Strips before measuring, so a value of "   " is refused here rather than
# surfacing as a litellm routing failure on the first call.
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _reject_blank(value: object) -> object:
    """Refuse a blank path string before Path turns it into something valid.

    Path("") is the current directory and Path("  ") is a file named with
    spaces, so neither fails on its own. A blank sandbox_db would surface
    much later as a puzzling SQLite error.
    """
    if isinstance(value, str) and not value.strip():
        raise ValueError("must not be blank")
    return value


# Valid paths are kept exactly as entered.
NonBlankPath = Annotated[Path, BeforeValidator(_reject_blank)]


class Strict(BaseModel):
    # extra="forbid" turns a misspelled key into an error naming the key,
    # rather than a setting that silently does nothing.
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class LlmSettings(Strict):
    model: NonBlank
    api_base: NonBlank
    temperature: float = Field(ge=0.0, le=2.0)
    timeout_seconds: int = Field(gt=0)
    max_tokens: int = Field(gt=0)

    @property
    def effective_api_base(self) -> str | None:
        """Where litellm should send the request, or None to let it decide.

        Only Ollama takes our endpoint. A hosted provider has its own, and
        pointing it at host.docker.internal would break every call.
        """
        if not self.model.startswith(OLLAMA_PREFIXES):
            return None
        # The env var wins, so a reviewer on bare-metal Linux can set
        # localhost:11434 without editing the file.
        return os.environ.get("OLLAMA_API_BASE") or self.api_base


class AgentSettings(Strict):
    # A ceiling on model calls per customer message, so a confused turn ends.
    max_steps: int = Field(ge=1)
    # Identical lookups against unchanged state before the agent must speak.
    max_repeated_calls: int = Field(ge=1)


class DataSettings(Strict):
    tau2_dir: NonBlankPath
    sandbox_db: NonBlankPath


class TraceSettings(Strict):
    enabled: bool
    path: NonBlankPath


class Settings(Strict):
    llm: LlmSettings
    agent: AgentSettings
    data: DataSettings
    trace: TraceSettings


def load_config(path: str | Path = "config.yaml") -> Settings:
    """Load and validate the configuration file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} is missing. The repository ships config.yaml at its root."
        ) from None

    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must hold a mapping of sections, got {type(raw).__name__}")
    return Settings(**raw)
