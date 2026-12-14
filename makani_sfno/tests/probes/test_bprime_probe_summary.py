"""The probe summary's per-run classification and the prereg's aggregate decisions, on synthetic inputs."""

import importlib.util
import json
import os

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "bprime_probe_summary", os.path.join(_HERE, "..", "..", "polaris", "bprime_probe_summary.py"))
summ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summ)


def _write_run(d, arm, skip_steps=(), n=600, nch=3, nlead=2, ranks=2, spike_at=None):
    os.makedirs(d, exist_ok=True)
    json.dump({"arm": arm, "channel_names": ["PS", "Z3_l17", "T_l17"][:nch], "n_future": nlead - 1}, open(
        os.path.join(d, "probe_meta.json"), "w"))
    steps = np.arange(1, n + 1)
    for rk in range(ranks):
        terms = np.full((n, 2, nch * nlead), 0.01, dtype=np.float32)
        loss = np.full(n, 0.01)
        if spike_at is not None:
            terms[spike_at - 1, 1, 4] = 1e6          # lead 1, channel Z3_l17
            loss[spike_at - 1] = 1e5 if rk == 1 else 0.02
        np.savez(os.path.join(d, "r_rank%02d.npz" % rk), step=steps, lr=np.full(n, 2e-3), loss=loss,
                 gnorm=np.where(np.isin(steps, skip_steps), 5e8, 0.05), skipped=np.isin(steps, skip_steps).astype(int),
                 ids=np.zeros((n, 2), dtype=np.int64), terms=terms)


def test_run_classifies_and_names_the_exploding_term(tmp_path):
    d = str(tmp_path / "bp")
    _write_run(d, "bprime", skip_steps=(447,), spike_at=447)
    out = str(tmp_path / "s.json")
    assert summ.run(d, out) == 0
    s = json.load(open(out))
    assert s["r_class"] == "RECUR_NEAR" and s["events"] == [447]
    ev = s["event_detail"][0]
    assert ev["worst_rank"] == 1
    assert ev["top_terms"][0] == {"lead": 1, "channel": "Z3_l17", "term": pytest.approx(1e6)}
    _write_run(str(tmp_path / "far"), "bprime", skip_steps=(900,), n=1000)
    assert summ.run(str(tmp_path / "far"), out) == 0 and json.load(open(out))["r_class"] == "RECUR_ELSEWHERE"
    _write_run(str(tmp_path / "none"), "g4d")
    assert summ.run(str(tmp_path / "none"), out) == 0 and json.load(open(out))["r_class"] == "NO_EVENT"


def _s(arm, r_class, lam1, lam447, valid=True):
    return {"arm": arm, "r_class": r_class,
            "h": {"batches": [{"step": 1, "pre": {"lambda": lam1, "valid": valid}},
                              {"step": 447, "pre": {"lambda": lam447, "valid": valid}}]}}


@pytest.mark.parametrize("rows,h,r", [
    ([_s("bprime", "RECUR_NEAR", 60, 61), _s("bprime", "RECUR_ELSEWHERE", 58, 62), _s("g4d", "NO_EVENT", 10, 11),
      _s("s1", "NO_EVENT", 12, 10)], "SHARPNESS_SUPPORTED", "STATE_DRIVEN"),
    ([_s("bprime", "NO_EVENT", 10, 11), _s("bprime", "NO_EVENT", 10.5, 11), _s("g4d", "NO_EVENT", 10, 11),
      _s("s1", "NO_EVENT", 9.5, 10)], "SHARPNESS_REFUTED", "CHANCE_OR_FAULT_FAVOURED"),
    ([_s("bprime", "RECUR_NEAR", 30, 31), _s("bprime", "NO_EVENT", 30, 30), _s("g4d", "NO_EVENT", 10, 11),
      _s("s1", "RECUR_NEAR", 20, 20)], "INCONCLUSIVE", "MIXED"),
    ([_s("bprime", "NO_EVENT", 60, 61), _s("bprime", "NO_EVENT", 15, 61), _s("g4d", "NO_EVENT", 10, 11),
      _s("s1", "NO_EVENT", 10, 10)], "INCONCLUSIVE+H_NOISY", "CHANCE_OR_FAULT_FAVOURED"),
    ([_s("bprime", "NO_EVENT", 60, 61, valid=False), _s("bprime", "NO_EVENT", 60, 61, valid=False),
      _s("g4d", "NO_EVENT", 10, 11), _s("s1", "NO_EVENT", 10, 10)], "H_INVALID", "CHANCE_OR_FAULT_FAVOURED"),
])
def test_aggregate_decisions(tmp_path, capsys, rows, h, r):
    paths = []
    for i, row in enumerate(rows):
        p = str(tmp_path / ("s%d.json" % i))
        json.dump(row, open(p, "w"))
        paths.append(p)
    assert summ.aggregate(paths) == 0
    assert "BPRIME_PROBE_DECISION h=%s r=%s" % (h, r) in capsys.readouterr().out


def test_aggregate_refuses_wrong_arm_set(tmp_path, capsys):
    p = str(tmp_path / "a.json")
    json.dump(_s("bprime", "NO_EVENT", 1, 1), open(p, "w"))
    assert summ.aggregate([p]) == 2
    assert "ERROR BPRIME_PROBE_AGG_ARMS" in capsys.readouterr().out


# ---- addendum 1 (probe HZ) --------------------------------------------------------------------------------------
def _hz_file(tmp_path, per_step, valid=True):
    batches = []
    for step, lams in per_step.items():
        batches.append({"step": step, "variants": {k: {"lambda": v, "valid": valid} for k, v in lams.items()}})
    p = str(tmp_path / "h.json")
    json.dump({"batches": batches}, open(p, "w"))
    return p


@pytest.mark.parametrize("per_step,want", [
    ({1: dict(full=100, z3low_off=30, z3low_only=80, ps_off=95), 447: dict(full=90, z3low_off=40, z3low_only=70, ps_off=90)},
     "Z3_DRIVES_SHARPNESS"),
    ({1: dict(full=100, z3low_off=95, z3low_only=10, ps_off=60), 447: dict(full=90, z3low_off=85, z3low_only=9, ps_off=50)},
     "Z3_NOT_DRIVER"),
    ({1: dict(full=100, z3low_off=62, z3low_only=40, ps_off=95), 447: dict(full=90, z3low_off=30, z3low_only=70, ps_off=90)},
     "PARTIAL"),
])
def test_hz_decisions(tmp_path, capsys, per_step, want):
    assert summ.hz(_hz_file(tmp_path, per_step)) == 0
    assert "BPRIME_PROBE_HZ_DECISION hz=%s" % want in capsys.readouterr().out


def test_hz_invalid_and_g4d_ratio(tmp_path, capsys):
    assert summ.hz(_hz_file(tmp_path, {1: dict(full=1, z3low_off=1, z3low_only=1)}, valid=False)) == 0
    assert "hz=HZ_INVALID" in capsys.readouterr().out
    g = str(tmp_path / "g4d.json")
    json.dump({"arm": "g4d", "h": {"batches": [{"step": 1, "pre": {"lambda": 20.0, "valid": True}}]}}, open(g, "w"))
    p = _hz_file(tmp_path, {1: dict(full=100, z3low_off=30, z3low_only=80)})
    assert summ.hz(p, g) == 0
    out = capsys.readouterr().out
    assert '"z3low_off_vs_g4d_full": 1.5' in out
