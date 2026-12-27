from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from config import load_config
from loop_guard import LoopGuard
from tools import ToolError, ToolResult

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"
MISSING = ToolResult(False, error=ToolError.ORDER_NOT_FOUND)


def write_config(tmp_path, **overrides):
    """The shipped config with a few values replaced."""
    raw = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    for section, values in overrides.items():
        if values is None:
            del raw[section]
        else:
            raw[section].update(values)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_the_shipped_config_loads(tmp_path):
    settings = load_config(REPO_CONFIG)
    assert settings.agent.max_repeated_calls == 2
    assert settings.agent.max_steps == 20
    assert settings.llm.temperature == 0.0


def test_raising_the_limit_changes_when_the_agent_stops(tmp_path):
    # The point of the loader: a changed setting has to change behaviour.
    settings = load_config(write_config(tmp_path, agent={"max_repeated_calls": 3}))
    guard = LoopGuard(settings.agent.max_repeated_calls)

    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is True


def test_a_limit_of_two_stops_on_the_second_lookup(tmp_path):
    # An explicit limit, not the shipped one: changing a default should break
    # only the test that documents the defaults.
    settings = load_config(write_config(tmp_path, agent={"max_repeated_calls": 2}))
    guard = LoopGuard(settings.agent.max_repeated_calls)

    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is True


@pytest.mark.parametrize(
    ("section", "values"),
    [
        ("agent", {"max_repeated_calls": 0}),
        ("agent", {"max_steps": 0}),
        ("llm", {"temperature": -1}),
        ("llm", {"temperature": 3}),
        ("llm", {"timeout_seconds": 0}),
        ("llm", {"max_tokens": 0}),
        ("llm", {"model": ""}),
        # min_length alone counts spaces, so these must be stripped first.
        ("llm", {"model": "   "}),
        ("llm", {"api_base": "  "}),
        ("llm", {"api_base": ""}),
        # Path("") is the current directory; Path("  ") is a file of spaces.
        ("data", {"tau2_dir": ""}),
        ("data", {"tau2_dir": "  "}),
        ("data", {"sandbox_db": ""}),
        ("data", {"sandbox_db": "  "}),
        ("trace", {"path": ""}),
        ("trace", {"path": "  "}),
    ],
)
def test_an_unusable_value_is_refused(tmp_path, section, values):
    with pytest.raises(ValidationError, match=next(iter(values))):
        load_config(write_config(tmp_path, **{section: values}))


def test_a_misspelled_setting_names_itself(tmp_path):
    path = write_config(tmp_path, agent={"max_repeat_calls": 2})
    with pytest.raises(ValidationError, match="max_repeat_calls"):
        load_config(path)


def test_a_missing_section_names_itself(tmp_path):
    with pytest.raises(ValidationError, match="trace"):
        load_config(write_config(tmp_path, trace=None))


def test_a_missing_file_says_where_the_real_one_lives(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.yaml at its root"):
        load_config(tmp_path / "nowhere.yaml")


def test_a_file_that_is_not_a_mapping_is_refused(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping of sections"):
        load_config(path)


def test_ollama_uses_the_configured_endpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    settings = load_config(write_config(tmp_path, llm={"model": "ollama_chat/qwen3:14b"}))
    assert settings.llm.effective_api_base == "http://host.docker.internal:11434"


def test_the_environment_overrides_the_endpoint_for_ollama(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_API_BASE", "http://localhost:11434")
    settings = load_config(write_config(tmp_path, llm={"model": "ollama_chat/qwen3:14b"}))
    assert settings.llm.effective_api_base == "http://localhost:11434"


@pytest.mark.parametrize("model", ["gpt-5.2", "anthropic/claude-opus-5-5", "gemini/pro"])
def test_a_hosted_model_keeps_its_own_endpoint(tmp_path, monkeypatch, model):
    # Pointing a hosted provider at host.docker.internal breaks every call,
    # so our endpoint applies to Ollama alone.
    monkeypatch.setenv("OLLAMA_API_BASE", "http://localhost:11434")
    settings = load_config(write_config(tmp_path, llm={"model": model}))
    assert settings.llm.effective_api_base is None


def test_the_plain_ollama_prefix_is_still_treated_as_ollama(tmp_path, monkeypatch):
    # ollama/ reaches the completion endpoint and drops tool definitions, so
    # llm.py refuses it, but it is still Ollama for endpoint purposes.
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    settings = load_config(write_config(tmp_path, llm={"model": "ollama/qwen3:14b"}))
    assert settings.llm.effective_api_base == "http://host.docker.internal:11434"


def test_paths_arrive_as_paths(tmp_path):
    settings = load_config(REPO_CONFIG)
    assert isinstance(settings.data.sandbox_db, Path)
    assert isinstance(settings.trace.path, Path)


def test_surrounding_whitespace_is_stripped_from_the_model_string(tmp_path):
    settings = load_config(
        write_config(tmp_path, llm={"model": "  ollama_chat/qwen3:14b  "})
    )
    assert settings.llm.model == "ollama_chat/qwen3:14b"
    # Still recognised as Ollama once trimmed.
    assert settings.llm.effective_api_base is not None
