from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from climateclaw.core.available_chatbots import model_is_gpt, model_is_gpt_5
from climateclaw.services.streaming.openai_helpers import help_convert_sv_ccrm
from climateclaw.services.streaming.stream_variants import parse_examples_jsonl

"""
Prompt loading & assembly (non-streaming), single API for all models.

What this module does
---------------------
• Pick a prompt-set directory based on the model: GPT models use baseline,
  every other model uses local_model
• Load the prompt assets: starting_prompt.md (required), examples.jsonl and
  summary_prompt.md (each used only if the file exists)
• Build OpenAI Chat messages in this order:
    1) System(starting_prompt)   [name="prompt"]
    2) Example conversation messages (from examples.jsonl via StreamVariants)
    3) System(summary_prompt)    [name="prompt"]

Differences from Rust (documented for future parity)
----------------------------------------------------
"""


logger = logging.getLogger(__name__)

# Filenames we expect in a prompt set
STARTING_TXT = "starting_prompt.md"
SUMMARY_TXT = "summary_prompt.md"
EXAMPLES_JL = "examples.jsonl"

PACKAGE_DIR = Path(__file__).resolve().parents[1]

# Where we’ll look for prompts
BASELINE_DIRS = [
    PACKAGE_DIR / "prompt_library" / "baseline",
]

GPT5_DIRS = [
    PACKAGE_DIR / "prompt_library" / "gpt_5",
]

LOCAL_MODEL_DIRS = [
    PACKAGE_DIR / "prompt_library" / "local_model",
]


def _resolve_baseline_dir() -> Path:
    logger.info("Using the baseline prompt set.")
    for d in BASELINE_DIRS:
        # Only the starting prompt is required; see _load_prompts.
        if (d / STARTING_TXT).is_file():
            return d
    tried = [str(d.resolve()) for d in BASELINE_DIRS]
    raise FileNotFoundError(f"Baseline prompt set not found. Tried: {tried}")


def _resolve_gpt5_dir_or_placeholder() -> Path:
    # Placeholder policy: until GPT-5 is implemented, fall back to baseline.
    logger.warning(
        "GPT-5 prompting is a placeholder; falling back to BASELINE prompt set."
    )
    return _resolve_baseline_dir()


def _resolve_local_model_dir() -> Path:
    logger.info("Using the local model prompt set.")
    for d in LOCAL_MODEL_DIRS:
        # Only the starting prompt is required; see _load_prompts.
        if (d / STARTING_TXT).is_file():
            return d
    tried = [str(d.resolve()) for d in LOCAL_MODEL_DIRS]
    raise FileNotFoundError(f"Local model prompt set not found. Tried: {tried}")


def _pick_prompt_dir(model: str) -> Path:
    if model_is_gpt_5(model):
        return _resolve_gpt5_dir_or_placeholder()
    elif model_is_gpt(model):
        return _resolve_baseline_dir()
    return _resolve_local_model_dir()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=256)
def _load_prompts(
    model: str,
) -> dict[Literal["starting", "summary", "examples_path"], str]:
    """
    Load raw prompt assets for the given model.

    The starting prompt is required. The summary prompt and the examples are
    optional: each is used only if its file exists in the prompt set.

    Returns:
        {
          "starting": str,          # file contents
          "summary": str,           # file contents, "" if the file is missing
          "examples_path": str      # absolute path to examples.jsonl
        }
    """
    prompt_dir = _pick_prompt_dir(model)
    starting = _read_text(prompt_dir / STARTING_TXT)
    summary_path = prompt_dir / SUMMARY_TXT
    summary = _read_text(summary_path) if summary_path.is_file() else ""
    examples_path = str((prompt_dir / EXAMPLES_JL).resolve())
    loaded = [
        name
        for name in (STARTING_TXT, EXAMPLES_JL, SUMMARY_TXT)
        if (prompt_dir / name).is_file()
    ]
    logger.info(
        "Loaded prompt set for model='%s' from %s: %s",
        model,
        prompt_dir,
        ", ".join(loaded),
    )
    return {"starting": starting, "summary": summary, "examples_path": examples_path}


def _as_system_message(text: str) -> dict[str, Any]:
    return {"role": "system", "content": text}


def _load_examples_as_messages(examples_path: str | Path) -> list[dict]:
    """
    Read examples.jsonl from disk, convert wire → class → OpenAI chat messages.
    Safe if missing/empty (returns []).
    """
    svs = parse_examples_jsonl(examples_path)  # wire → classes
    # Rust passes include_images = false for examples
    return help_convert_sv_ccrm(
        svs,
        include_images=False,
        include_meta=True,  # parity note: Rust typically drops meta; we keep for now
    )  # type: ignore[return-value]


def get_entire_prompt(user_id: str, thread_id: str, model: str) -> list[dict[str, Any]]:
    """
    Build the full, ordered message list for a completion request (non-streaming).
    Order: [ System(starting), *examples, System(summary) ]
    The summary message is left out when the prompt set has no summary prompt.
    """
    assets = _load_prompts(model)
    messages: list[dict[str, Any]] = []
    messages.append(_as_system_message(assets["starting"]))
    messages.extend(_load_examples_as_messages(assets["examples_path"]))
    if assets["summary"].strip():
        messages.append(_as_system_message(assets["summary"]))

    # Optional: mark placeholder when model is GPT-5 (useful for debugging)
    if model_is_gpt_5(model):
        logger.info(
            "GPT-5 placeholder active: baseline prompts used for model='%s'.", model
        )
    return messages


def get_entire_prompt_json(user_id: str, thread_id: str, model: str) -> str:
    """Return the entire prompt as JSON string (useful for debugging & tests)."""
    return json.dumps(get_entire_prompt(user_id, thread_id, model), ensure_ascii=False)
