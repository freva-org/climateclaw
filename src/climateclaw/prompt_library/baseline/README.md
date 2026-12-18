# Baseline prompt set

This prompt set is for the OpenAI `gpt-4.1` model. `local_model/` is the main
prompt set; this one is kept as a working fallback for when a GPT model is
needed.

Keep it usable, but it is not tested as extensively as `local_model/`:

* Carry over important changes from `local_model/`, such as new analysis rules
  or changes to how tools are used.
* Check the changes with a few prompts on `gpt-4.1`. A full evaluation run is
  not needed.

Tool descriptions are shared by all prompt sets and are tuned for the local
model. When `gpt-4.1` uses a tool differently than intended, fix it in this
set's `starting_prompt.md`, not in the tool description. For example, the rule
to call `web_search` for DKRZ, Levante, Slurm, ICON and EasyGems questions is in
the starting prompt here.

`core/prompting.py` selects this set only for GPT models (names starting with
`gpt-`). Every other model uses `local_model/`.

Only `starting_prompt.md`, `examples.jsonl` and `summary_prompt.md` are loaded;
this README is not sent to the model.
