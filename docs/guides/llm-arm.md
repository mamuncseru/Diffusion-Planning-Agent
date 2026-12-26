# The LLM planner arm

!!! warning "In progress"
    The LLM arm is built and tested against the offline mock backend. The real
    `Qwen2.5` run is Phase 5 of the [roadmap](../roadmap.md) and has not been
    published yet.

The LLM arm answers the practical question the project was set: how does a
prompted LLM compare? It is kept **outside** the controlled comparison, because
it is given the domain rules in its prompt, while the learned arms had to infer
them from plans.

## Backends

Both backends implement the same `LLMBackend` interface and are selected with
`get_backend`:

| Backend | Use | Needs |
| --- | --- | --- |
| `mock` | Exercise the whole prompt → parse → score → ledger path offline | Nothing |
| `hf` | A real `transformers` model, resolved from the local Hugging Face cache | GPU, cached weights |

The mock is not trying to imitate an LLM's prose. It reads the task back out of
the prompt and answers at a chosen `competence`: 1.0 emits a rule-based plan,
0.0 emits noise, and values in between corrupt that fraction of actions. Most
bugs in an LLM arm live in the plumbing around the model, and they are much
easier to find against a backend whose right answer you already know.

## Running it

```bash
# offline, deterministic, CPU
python bench/run_llm.py --backend mock --competence 0.8

# real model
python bench/run_llm.py --backend hf --model Qwen/Qwen2.5-7B-Instruct \
  --test-families 60 --samples 1 --temperature 0.7 --batch-size 8
```

## Parse statistics

The script reports how parsing went alongside the table. Against the mock at
`--competence 0.8`:

```text
parsing: {"calls": 180, "empty_completions": 0, "no_marker": 0,
          "actions_parsed": 4653, "plans_with_no_actions": 0,
          "mean_actions_per_plan": 25.85, "frac_unparseable": 0.0}
```

If more than 10% of completions yield no actions at all, it prints a warning.
Then the table is measuring the prompt and parser as much as the model, and the
completions should be inspected before reading it as planning ability.
