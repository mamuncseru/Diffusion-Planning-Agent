"""Phase 5: the LLM planner arm, against the same tasks and the same scoring.

Kept separate from the controlled comparison on purpose. `ar` versus
`diffusion` isolates decode order -- same backbone, same data, same budget. This
arm differs in every way at once *and* is handed the rules in its prompt, which
the learned arms had to infer from plans. Whatever it scores, it is not evidence
about decoding order, and the report says so.

Defaults to the offline mock backend so the whole path runs with no GPU.
"""

import argparse
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dfp.backends import get_backend  # noqa: E402
from dfp.envs import TIER_NAMES, families  # noqa: E402
from dfp.eval import evaluate, format_table  # noqa: E402
from dfp.planners import LLMPlanner, MyopicPlanner, OraclePlanner, RandomPlanner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mock", choices=["mock", "hf"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--competence", type=float, default=0.8, help="mock backend only")
    ap.add_argument("--test-families", type=int, default=60)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="runs/llm.json")
    args = ap.parse_args()

    kw = ({"competence": args.competence} if args.backend == "mock"
          else {"model_name": args.model, "batch_size": args.batch_size})
    backend = get_backend(args.backend, **kw)

    arms = {
        "random": RandomPlanner(),
        "myopic": MyopicPlanner(),
        "llm": LLMPlanner(backend, temperature=args.temperature),
        "oracle": OraclePlanner(shuffle=True),
    }
    fams = families(args.test_families, seed0=2_000_000)
    report = evaluate(arms, fams, TIER_NAMES, samples=args.samples,
                      seed=2_000_000, baseline="myopic")
    llm_arm = arms["llm"]
    st = dict(llm_arm.stats)
    st["mean_actions_per_plan"] = round(
        st["actions_parsed"] / max(1, st["calls"]), 2)
    st["frac_unparseable"] = round(
        st["plans_with_no_actions"] / max(1, st["calls"]), 4)
    report["llm"] = {"backend": backend.name, "parse": st, "args": vars(args)}
    report["caveat"] = (
        "The LLM is given the domain rules in its prompt; the learned arms had "
        "to infer them from plans. This arm does not participate in the "
        "decode-order comparison."
    )

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(format_table(report, TIER_NAMES))
    print(f"\ncompute per plan: {report['compute_per_plan']['llm']}")
    print(f"backend: {backend.name}")
    print("parsing:", json.dumps(st))
    if st["frac_unparseable"] > 0.1:
        print("  NOTE: a large share of completions yielded no actions at all,"
              "\n  so this table is measuring the prompt/parse path as much as"
              "\n  the model. Inspect completions before reading it as planning"
              "\n  ability.")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
