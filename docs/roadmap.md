# Roadmap

The project is built in phases, and each phase's results were written up before
the next began. The full living plan, with every decision and its reasoning, is
[`ROADMAP.md`](https://github.com/mamuncseru/Diffusion-Planning-Agent/blob/main/ROADMAP.md)
in the repository.

| Phase | What | Status |
| --- | --- | --- |
| 0 | Scaffold, `forge` environment, exact oracle, span instrument | ✅ Done |
| 1 | Dataset, floors, scoring harness. Found two oracle bugs | ✅ Done |
| 2 | Autoregressive transformer, trained first | ✅ Done, and strong |
| 3 | Masked discrete diffusion planner, `T` sweep | ✅ Done, and it loses |
| 3b | Why it loses: denoiser diagnostic + decode-order ablation | ✅ Done |
| 4 | Closed-loop execution and replanning | ✅ Done |
| 5 | LLM planner (`mock` + `hf` backends, compute-matched best-of-N) | 🚧 Built and tested on mock; real `Qwen2.5` run pending |
| 6 | Full benchmark: all arms, all tiers, paired bootstrap CIs | ⏳ Not started |
| 7 | Report, plus a PDDL adapter as an out-of-domain check | ⏳ Not started |

## Two bugs worth knowing about

**The oracle scored 0.78, not 1.00** (Phase 1). Plan construction double-spent
shared intermediates (a `gear` needs a `steel` *and* an `ingot_iron`, and making
the `steel` itself burns an `ingot_iron`) and let goal targets consume each
other. Both are now caught by a structural test: optimal length is forced, so
**any plan shorter than `optimal_len` has spent something twice**.

**Extra diffusion budget appeared to hurt** (Phase 3). `T = 80` and `T = 160`
scored below `T = 40`. A "make progress every round" floor had silently turned
the cosine schedule into a linear one, while the ledger still billed rounds that
were skipped. Both are fixed and regression-tested; the corrected curve is
monotone.

## The sharpest follow-up

The finding applies to domains whose state is a deterministic function of the
plan prefix, because there the prefix carries everything and bidirectionality
has nothing to add. The real test of whole-sequence denoising is a domain with
**global constraints a prefix underdetermines**. Building one is the most
informative next step this project could take.
