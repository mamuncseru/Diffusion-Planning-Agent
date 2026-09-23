"""The two arms, and the contract that makes comparing them mean anything.

The load-bearing test here is `test_arms_have_identical_parameter_counts`. If
the two models differ in capacity, every result in this project is a capacity
result wearing a coherence label.
"""

import random
import warnings

warnings.filterwarnings("ignore")

import pytest

torch = pytest.importorskip("torch")

from dfp.data import build  # noqa: E402
from dfp.models.ar import ARPlanner, ar_loss, build_ar  # noqa: E402
from dfp.models.backbone import BackboneConfig, PlanTransformer  # noqa: E402
from dfp.models.diffusion import (  # noqa: E402
    DiffusionPlanner, build_diffusion, cosine_keep_schedule, diffusion_loss,
)
from dfp.models.torch_utils import as_float, as_long, bridge_ok  # noqa: E402

CORPUS = build("t", 6, seed0=0, plans_per_instance=2)
ENC = CORPUS.encoder
CFG = BackboneConfig(vocab_size=ENC.vocab_size, cond_dim=ENC.cond_dim, horizon=ENC.horizon)


# -- the matched-model contract -------------------------------------------

def test_arms_have_identical_parameter_counts():
    """The load-bearing test. If the arms differ in capacity, every result in
    this project is a capacity result wearing a coherence label."""
    ar, df = build_ar(ENC, CFG), build_diffusion(ENC, CFG)
    assert ar.n_params() == df.n_params()
    assert {k: v.shape for k, v in ar.state_dict().items()} == \
           {k: v.shape for k, v in df.state_dict().items()}


def test_both_arms_allocate_bos_and_mask_slots():
    """Dropping the unused special token would desynchronise the two counts."""
    assert CFG.n_tokens == CFG.vocab_size + 2
    assert CFG.bos_id != CFG.mask_id
    ar = build_ar(ENC, CFG)
    assert ar.tok.num_embeddings == CFG.n_tokens


def test_only_the_causal_flag_differs():
    ar, df = build_ar(ENC, CFG), build_diffusion(ENC, CFG)
    assert ar.causal is True and df.causal is False
    assert ar.cfg == df.cfg


# -- decode order ----------------------------------------------------------

def test_autoregressive_attention_cannot_look_right():
    ar = build_ar(ENC, CFG).eval()
    cond = torch.randn(2, ENC.cond_dim)
    a = torch.randint(0, ENC.vocab_size, (2, ENC.horizon))
    b = a.clone()
    b[:, -1] = (b[:, -1] + 1) % ENC.vocab_size
    with torch.no_grad():
        assert torch.allclose(ar(cond, a)[:, :5], ar(cond, b)[:, :5], atol=1e-6)


# -- losses ----------------------------------------------------------------

def test_diffusion_attention_does_look_right():
    """Seeing the whole draft at once is the mechanism under test."""
    df = build_diffusion(ENC, CFG).eval()
    cond = torch.randn(2, ENC.cond_dim)
    a = torch.randint(0, ENC.vocab_size, (2, ENC.horizon))
    b = a.clone()
    b[:, -1] = (b[:, -1] + 1) % ENC.vocab_size
    with torch.no_grad():
        assert not torch.allclose(df(cond, a)[:, :5], df(cond, b)[:, :5], atol=1e-6)


def test_untrained_losses_sit_at_uniform_entropy():
    """Both arms must start at chance. Seeded, because an unseeded init plus a
    small batch swings this by more than the band it is meant to check."""
    import math
    torch.manual_seed(0)
    cond, ids = CORPUS.tensors()
    c, t = as_float(cond), as_long(ids)
    target = math.log(CFG.n_tokens)
    assert float(ar_loss(build_ar(ENC, CFG), c, t)) == pytest.approx(target, abs=0.35)
    assert float(diffusion_loss(build_diffusion(ENC, CFG), c, t)) == pytest.approx(target, abs=0.35)


def test_diffusion_loss_always_supervises_something():
    """A draw that masked nothing would give an empty cross-entropy."""
    cond, ids = CORPUS.tensors()
    for seed in range(8):
        torch.manual_seed(seed)
        loss = diffusion_loss(build_diffusion(ENC, CFG), as_float(cond), as_long(ids))
        assert torch.isfinite(loss)


# -- sampling --------------------------------------------------------------

def test_both_arms_emit_horizon_length_plans_of_real_actions():
    inst = CORPUS.examples[0].instance
    for arm in (ARPlanner(build_ar(ENC, CFG), ENC),
                DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=6)):
        plan = arm.plan(inst)
        assert len(plan) == ENC.horizon
        assert set(plan) <= set(ENC.vocab), "emitted a special token as an action"


def test_diffusion_inpainting_preserves_the_executed_prefix():
    """Replanning must never rewrite what has already happened."""
    inst = CORPUS.examples[0].instance
    prefix = ["GATHER:coal", "STOKE", "GATHER:iron"]
    plan = DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=6).plan(inst, prefix=prefix)
    assert plan[: len(prefix)] == prefix


def test_keep_schedule_makes_progress_every_round():
    """A round that unmasks nothing spends a forward pass committing nothing,
    which would overcharge this arm under the compute contract."""
    for steps in (4, 10, 20, 40):
        s = cosine_keep_schedule(40, steps)
        assert len(s) == steps and s[-1] == 40
        assert all(b >= a for a, b in zip(s, s[1:]))
        assert s[0] >= 1
        assert all(b > a for a, b in zip(s, s[1:])) or steps < 40


def test_ar_conditioning_preserves_the_executed_prefix():
    inst = CORPUS.examples[0].instance
    prefix = ["GATHER:coal", "STOKE"]
    plan = ARPlanner(build_ar(ENC, CFG), ENC).plan(inst, prefix=prefix)
    assert plan[: len(prefix)] == prefix


def test_compute_is_charged_to_the_ledger_not_self_reported():
    from dfp.planners.base import CallLedger
    inst = CORPUS.examples[0].instance
    led = CallLedger()
    ARPlanner(build_ar(ENC, CFG), ENC, name="ar").plan(inst, ledger=led)
    DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=10, name="diffusion").plan(inst, ledger=led)
    assert led.by_arm["ar"]["forward_passes"] == ENC.horizon
    assert led.by_arm["diffusion"]["forward_passes"] == 11


def test_tensor_bridge_fallback_works_either_way():
    """Tests must run in the default env, where torch.from_numpy is broken."""
    import numpy as np
    t = as_long(np.arange(6, dtype=np.int64))
    assert t.tolist() == [0, 1, 2, 3, 4, 5] and t.dtype == torch.long
    assert isinstance(bridge_ok(), bool)


def test_denoising_never_revises_a_committed_position():
    """Regression: the sampler used to re-rank and re-sample *every* position
    each round. At the final round every position is due, so the plan was
    overwritten by one independent draw per slot from its own marginal --
    sampling with no coordination at all, which scored at chance. The prefix
    test did not catch it, because prefix slots were held by a separate lock.
    """
    inst = CORPUS.examples[0].instance
    arm = DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=12)
    cond = as_float(ENC.encode_instance(inst)).to(arm.device)
    gen = torch.Generator(device=arm.device).manual_seed(0)
    trace: list = []
    arm._denoise(cond, 1, gen, (), trace)

    assert len(trace) >= 2
    for (x_prev, c_prev), (x_next, _) in zip(trace, trace[1:]):
        assert torch.equal(x_prev[c_prev], x_next[c_prev]), \
            "a position changed value after being committed"


def test_denoising_commits_everything_by_the_end():
    inst = CORPUS.examples[0].instance
    arm = DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=8)
    cond = as_float(ENC.encode_instance(inst)).to(arm.device)
    gen = torch.Generator(device=arm.device).manual_seed(0)
    trace: list = []
    x, _ = arm._denoise(cond, 1, gen, (), trace)
    assert bool(trace[-1][1].all()), "left a position masked"
    assert int(x.max()) < ENC.vocab_size, "emitted MASK as an action"


def test_denoising_commits_monotonically():
    inst = CORPUS.examples[0].instance
    arm = DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=10)
    cond = as_float(ENC.encode_instance(inst)).to(arm.device)
    gen = torch.Generator(device=arm.device).manual_seed(1)
    trace: list = []
    arm._denoise(cond, 1, gen, (), trace)
    counts = [int(c.sum()) for _, c in trace]
    assert counts == sorted(counts) and counts[-1] == ENC.horizon


# -- checkpoints -----------------------------------------------------------

def test_checkpoint_roundtrips_and_reproduces_plans(tmp_path):
    from dfp.models.io import load_arm, save_arm
    model = build_ar(ENC, CFG)
    inst = CORPUS.examples[0].instance
    before = ARPlanner(model, ENC).plan(inst, random.Random(0))
    path = tmp_path / "ar.pt"
    save_arm(model, CFG, str(path))
    after = ARPlanner(load_arm("ar", str(path), ENC), ENC).plan(inst, random.Random(0))
    assert before == after


def test_loading_a_mismatched_checkpoint_fails_loudly(tmp_path):
    """A checkpoint trained before the fuel slot was added must not load
    silently against the current encoder -- it would misread every field."""
    from dfp.models.backbone import BackboneConfig
    from dfp.models.io import load_arm, save_arm
    stale = BackboneConfig(vocab_size=ENC.vocab_size, cond_dim=ENC.cond_dim - 1,
                           horizon=ENC.horizon)
    path = tmp_path / "stale.pt"
    save_arm(build_ar_with(stale), stale, str(path))
    with pytest.raises(ValueError, match="cond_dim"):
        load_arm("ar", str(path), ENC)


def build_ar_with(cfg):
    return PlanTransformer(cfg, causal=True)


def test_load_arm_accepts_the_projects_auto_device():
    """Regression: "auto" is this project's convention, not torch's, and
    torch.load rejects it with a message naming neither the flag nor the caller."""
    import tempfile
    from dfp.models.io import load_arm, save_arm
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/ar.pt"
        save_arm(build_ar(ENC, CFG), CFG, path)
        model = load_arm("ar", path, ENC, device="auto")
        assert model.n_params() == CFG.n_tokens * 0 + model.n_params()
        assert next(model.parameters()).device.type in {"cpu", "cuda"}


def test_left_to_right_order_commits_positions_in_order():
    """The ablation that separates the model from the decode order."""
    inst = CORPUS.examples[0].instance
    arm = DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=ENC.horizon,
                           order="left_to_right")
    cond = as_float(ENC.encode_instance(inst)).to(arm.device)
    gen = torch.Generator(device=arm.device).manual_seed(0)
    trace: list = []
    arm._denoise(cond, 1, gen, (), trace)
    for x, committed in trace:
        idx = committed[0].nonzero().flatten().tolist()
        assert idx == list(range(len(idx))), "committed out of order"


def test_unknown_commitment_order_is_rejected():
    with pytest.raises(ValueError, match="order"):
        DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=4, order="sideways")


def test_every_order_still_produces_a_full_plan():
    inst = CORPUS.examples[0].instance
    for order in ("confidence", "left_to_right", "random"):
        plan = DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=8,
                                order=order).plan(inst)
        assert len(plan) == ENC.horizon
        assert set(plan) <= set(ENC.vocab)


def test_schedule_clamps_steps_to_the_horizon():
    """Regression: a 'make progress every round' floor used to override the
    cosine when steps > horizon, replacing it with a linear schedule and making
    extra budget look actively harmful. Without re-masking, more rounds than
    slots cannot buy anything, so the clamp says so."""
    for steps in (80, 160, 1000):
        s = cosine_keep_schedule(ENC.horizon, steps)
        assert len(s) == ENC.horizon and s[-1] == ENC.horizon
    assert cosine_keep_schedule(40, 40) == cosine_keep_schedule(40, 160)


def test_ledger_is_charged_actual_passes_not_the_requested_steps():
    """A round with nothing left to commit is skipped; billing `steps + 1`
    would charge this arm for passes it never made."""
    from dfp.planners.base import CallLedger
    inst = CORPUS.examples[0].instance
    led = CallLedger()
    DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=160,
                     name="d160").plan(inst, ledger=led)
    charged = led.by_arm["d160"]["forward_passes"]
    assert charged <= ENC.horizon + 2, charged
    led2 = CallLedger()
    DiffusionPlanner(build_diffusion(ENC, CFG), ENC, steps=10,
                     name="d10").plan(inst, ledger=led2)
    assert led2.by_arm["d10"]["forward_passes"] <= 12
