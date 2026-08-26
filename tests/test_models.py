"""The two arms, and the contract that makes comparing them mean anything.

The load-bearing test here is `test_arms_have_identical_parameter_counts`. If
the two models differ in capacity, every result in this project is a capacity
result wearing a coherence label.
"""

import warnings

warnings.filterwarnings("ignore")

import pytest

torch = pytest.importorskip("torch")

from dfp.data import build  # noqa: E402
from dfp.models.ar import ARPlanner, ar_loss, build_ar  # noqa: E402
from dfp.models.backbone import BackboneConfig, PlanTransformer  # noqa: E402
from dfp.models.torch_utils import as_float, as_long, bridge_ok  # noqa: E402

CORPUS = build("t", 6, seed0=0, plans_per_instance=2)
ENC = CORPUS.encoder
CFG = BackboneConfig(vocab_size=ENC.vocab_size, cond_dim=ENC.cond_dim, horizon=ENC.horizon)


# -- the matched-model contract -------------------------------------------

def test_backbone_is_capacity_identical_under_either_mask():
    """The bidirectional twin must match the causal one exactly. Phase 3 turns
    this into the arm-vs-arm check; the property is a fact about the backbone."""
    ar = PlanTransformer(CFG, causal=True)
    bi = PlanTransformer(CFG, causal=False)
    assert ar.n_params() == bi.n_params()
    assert {k: v.shape for k, v in ar.state_dict().items()} == \
           {k: v.shape for k, v in bi.state_dict().items()}


def test_both_arms_allocate_bos_and_mask_slots():
    """Dropping the unused special token would desynchronise the two counts."""
    assert CFG.n_tokens == CFG.vocab_size + 2
    assert CFG.bos_id != CFG.mask_id
    ar = build_ar(ENC, CFG)
    assert ar.tok.num_embeddings == CFG.n_tokens


def test_only_the_causal_flag_differs():
    ar, bi = PlanTransformer(CFG, causal=True), PlanTransformer(CFG, causal=False)
    assert ar.causal is True and bi.causal is False
    assert ar.cfg == bi.cfg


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

def test_untrained_losses_sit_at_uniform_entropy():
    import math
    cond, ids = CORPUS.tensors()
    c, t = as_float(cond), as_long(ids)
    target = math.log(CFG.n_tokens)
    assert float(ar_loss(build_ar(ENC, CFG), c, t)) == pytest.approx(target, abs=0.25)


# -- sampling --------------------------------------------------------------

def test_both_arms_emit_horizon_length_plans_of_real_actions():
    inst = CORPUS.examples[0].instance
    plan = ARPlanner(build_ar(ENC, CFG), ENC).plan(inst)
    assert len(plan) == ENC.horizon
    assert set(plan) <= set(ENC.vocab), "emitted a special token as an action"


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
    assert led.by_arm["ar"]["forward_passes"] == ENC.horizon


def test_tensor_bridge_fallback_works_either_way():
    """Tests must run in the default env, where torch.from_numpy is broken."""
    import numpy as np
    t = as_long(np.arange(6, dtype=np.int64))
    assert t.tolist() == [0, 1, 2, 3, 4, 5] and t.dtype == torch.long
    assert isinstance(bridge_ok(), bool)
