"""The opt-in training seed (B′ seed control, 2026-11-14).

Unset must be a no-op -- no RNG call, sampler seed 0 -- because every existing run,
and B′'s pairing with G4D, rests on makani's unseeded default. Set must change both
the weight init and the data order.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

from sfno_training.train_plasim import _maybe_seed_training  # noqa: E402
from sfno_training.trainer.plasim_trainer import _make_train_eval_sampler  # noqa: E402


def test_unset_seed_makes_no_rng_call():
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    assert _maybe_seed_training({}) is None
    assert _maybe_seed_training({"seed": None}) is None
    assert torch.equal(torch.get_rng_state(), before)


def test_seed_sets_the_generator_and_changes_init():
    assert _maybe_seed_training({"seed": 7}) == 7
    assert torch.initial_seed() == 7
    a = torch.nn.Linear(16, 16).weight.detach().clone()
    _maybe_seed_training({"seed": 7})
    b = torch.nn.Linear(16, 16).weight.detach().clone()
    _maybe_seed_training({"seed": 8})
    c = torch.nn.Linear(16, 16).weight.detach().clone()
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_sampler_default_seed_is_torch_default():
    s = _make_train_eval_sampler(list(range(64)), mode="train", num_replicas=2, rank=0)
    assert s.seed == 0
    assert _make_train_eval_sampler(list(range(64)), mode="train", num_replicas=1, rank=0) is None


def test_sampler_seed_changes_order_and_default_matches_explicit_zero():
    data = list(range(64))
    orders = {}
    for seed in (None, 0, 1):
        kw = {} if seed is None else {"seed": seed}
        s = _make_train_eval_sampler(data, mode="train", num_replicas=2, rank=0, **kw)
        s.set_epoch(3)
        orders[seed] = list(iter(s))
    assert orders[None] == orders[0]
    assert orders[0] != orders[1]
