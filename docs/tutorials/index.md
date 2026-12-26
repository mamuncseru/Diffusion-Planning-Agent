# Tutorials

Four short walkthroughs, in the order the project itself was built. Tutorials
01 and 02 need only the CPU and run in seconds. Tutorial 03 trains both planners
(a GPU helps, but is not required). Tutorial 04 reuses the checkpoints from 03.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Meet the forge domain](forge-domain.md) | Families, tiers, the exact solver, and how a violation is attributed to its cause | 10 min |
| 02 | [Reading the span instrument](span-instrument.md) | Scoring plans, span buckets, and why a raw long-span count is not evidence | 15 min |
| 03 | [Train both arms at matched budget](train-both-arms.md) | The matched-model and matched-compute contracts in practice, and the `T` sweep | 30 min |
| 04 | [Is it the model or the order?](decode-order.md) | The denoiser diagnostic and the decode-order ablation | 20 min |

All snippets assume you are at the repository root with `src/` on the path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```
