# Baseline prompt set

This prompt set was written and tested for OpenAI `gpt-4.1` model. GPT models are
currently not used in production or development, so this set is **not
maintained**: prompt changes are made in `local_model/` only.

It is kept as a fallback in case GPT models are used again. Before using it
with a GPT model, review it against `local_model/` and test it.

`core/prompting.py` selects this set only for GPT models (names starting with
`gpt-`). Every other model uses `local_model/`.

Only `starting_prompt.md`, `examples.jsonl` and `summary_prompt.md` are loaded;
this README is not sent to the model.
