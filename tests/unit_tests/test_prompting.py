from pathlib import Path

import pytest

from climateclaw.core import prompting as P


def _write_prompt_set(directory: Path, start: str, end: str) -> Path:
    directory.mkdir()
    (directory / "starting_prompt.md").write_text(start, encoding="utf-8")
    (directory / "summary_prompt.md").write_text(end, encoding="utf-8")
    (directory / "examples.jsonl").write_text(
        '{"variant":"User","content":"u"}\n{"variant":"Assistant","content":"a"}\n',
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def prompt_sets(tmp_path: Path, monkeypatch):
    baseline = _write_prompt_set(tmp_path / "baseline", "BASELINE", "BASELINE END")
    local = _write_prompt_set(tmp_path / "local_model", "LOCAL", "LOCAL END")
    monkeypatch.setattr(P, "BASELINE_DIRS", [baseline])
    monkeypatch.setattr(P, "LOCAL_MODEL_DIRS", [local])
    P._load_prompts.cache_clear()
    yield
    P._load_prompts.cache_clear()


def test_get_entire_prompt_uses_assets_from_dir(prompt_sets):
    msgs = P.get_entire_prompt(user_id="u", thread_id="t", model="gpt-4.1")

    assert msgs[0]["role"] == "system" and msgs[0]["content"] == "BASELINE"
    # examples appear in the middle
    mids = [m["role"] for m in msgs[1:-1]]
    assert "user" in mids and "assistant" in mids
    assert msgs[-1]["role"] == "system" and msgs[-1]["content"] == "BASELINE END"


@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-4o", "gpt-5", "gpt-5-mini"])
def test_gpt_models_use_baseline(prompt_sets, model):
    msgs = P.get_entire_prompt(user_id="u", thread_id="t", model=model)

    assert msgs[0]["content"] == "BASELINE"


@pytest.mark.parametrize(
    "model",
    ["deepseek-v4.1", "gemma-4", "mistral-large", "hosted_vllm/model", "anything"],
)
def test_other_models_use_local_model(prompt_sets, model):
    msgs = P.get_entire_prompt(user_id="u", thread_id="t", model=model)

    assert msgs[0]["content"] == "LOCAL"
