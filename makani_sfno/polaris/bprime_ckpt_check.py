"""Stdlib checks for the B′ training wrapper (polaris_bprime_train.pbs). System python3 (3.6), no torch,
no yaml: it runs on the job's head node, where only the stdlib is known to work.

    newest  CKPT_DIR STAMP            before a (re)start: the newest ckpt_mp0_v*.tar (by mtime, makani's own
                                      rule) must open, carry epoch == version+1 and an EMA shadow. A damaged
                                      one -- a preemption inside the ~19 s in-place save + EMA rewrite -- is
                                      renamed <name>.bad_<STAMP> so makani resumes from the one before. At most
                                      one file is quarantined; a second bad file stops the job. If the
                                      quarantined file was the only one (v0), the run starts fresh.
                                      -> CKPT_NEWEST_OK version=V | CKPT_NONE[_AFTER_QUARANTINE]
                                         | ERROR CKPT_DAMAGED_TWICE
    verify  CKPT_DIR G4D_DIR V[,V..]  each version: epoch == V+1, EMA present, iters and the stored learning
                                      rate equal G4D's at the same version.         -> CKPT_VERIFY_OK
    config  RUN_CONFIG_JSON G4D_CONFIG_JSON ARM WEIGHTS_YAML EPOCHS
                                      the run's config.json equals G4D's except paths, run length, resuming, and
                                      the arm's own difference (B′: losses = the committed list; control:
                                      seed = 1).                                    -> CONFIG_PARITY_OK
    weights RECORD_JSON ARM WEIGHTS_YAML
                                      the weights makani built (loss_channel_weights.json) equal the committed
                                      list at float32 resolution (B′), or are constant 1/99 (control).
                                      -> TRAIN_LOSS_WEIGHTS_OK
    segments ARM EPOCHS FINAL_VERIFIED LOG [LOG..]
                                      continuity over the per-start logs: the first start fresh; a start that
                                      trained after an earlier start had trained resumed and reloaded the EMA
                                      (a start after starts that never finished an epoch may be fresh); no EMA
                                      re-seed warning; the seed (control) or its absence (B′) at every start;
                                      epoch EPOCHS summarised, unless FINAL_VERIFIED=1 (the wrapper verified
                                      the final checkpoint itself).                 -> SEGMENTS_OK

The checkpoint reader is ckpt_lr.py from runs/makani_mn_scaling/g4d_lr_schedule_2026-11-04 (only data.pkl is
unpickled, tensors stubbed out).
"""
import glob
import json
import os
import pickle
import re
import sys
import zipfile

ITERS_PER_EPOCH = 1368          # 43,776 samples / global batch 32, as in G4D
VERSION_RE = re.compile(r"ckpt_mp0_v(\d+)\.tar$")
ALLOWED_TO_DIFFER = {"_yaml_filename", "best_checkpoint_path", "checkpoint_path", "experiment_dir",
                     "wandb_dir", "max_epochs", "resuming"}


class _Stub(object):
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return super(_Unpickler, self).find_class(module, name)
        return type(str(name), (_Stub,), {})

    def persistent_load(self, pid):
        return None


def read(path):
    """dict(epoch, iters, lrs, ema) as stored in a makani legacy torch-zip checkpoint."""
    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n == "data.pkl" or n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise ValueError("expected one data.pkl in %s, found %d" % (path, len(pkl)))
        with z.open(pkl[0]) as f:
            d = _Unpickler(f).load()
    groups = (d.get("optimizer_state_dict") or {}).get("param_groups") or []
    return {"epoch": d.get("epoch"), "iters": d.get("iters"),
            "lrs": [g.get("lr") for g in groups],
            "ema": int(d.get("ema_state") is not None and d.get("ema_config") is not None)}


def _version(path):
    m = VERSION_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def _healthy(path):
    """(ok, reason) for one checkpoint file."""
    try:
        r = read(path)
    except Exception as exc:  # noqa: BLE001 -- any failure to open is the damage being looked for
        return False, "unreadable: %r" % (exc,)
    v = _version(path)
    if r["epoch"] != v + 1:
        return False, "epoch %s != version %d + 1" % (r["epoch"], v)
    if not r["ema"]:
        return False, "no EMA shadow (ema_state/ema_config missing)"
    return True, "epoch %s iters %s ema 1" % (r["epoch"], r["iters"])


def cmd_newest(ckpt_dir, stamp):
    quarantined = 0
    while True:
        files = glob.glob(os.path.join(ckpt_dir, "ckpt_mp0_v*.tar"))
        if not files:
            # Only one file can have been quarantined here, so it was v0 (or the only file): no complete
            # checkpoint ever existed and makani starts fresh, which is the run's correct continuation.
            print("CKPT_NONE%s dir=%s" % ("_AFTER_QUARANTINE" if quarantined else "", ckpt_dir))
            return 0
        newest = max(files, key=os.path.getmtime)
        ok, why = _healthy(newest)
        if ok:
            print("CKPT_NEWEST_OK version=%d %s quarantined=%d" % (_version(newest), why, quarantined))
            return 0
        if quarantined:
            print("ERROR CKPT_DAMAGED_TWICE: %s (%s) after one quarantine; stop and diagnose" % (newest, why))
            return 2
        os.rename(newest, "%s.bad_%s" % (newest, stamp))
        quarantined += 1
        print("CKPT_QUARANTINED %s -> .bad_%s (%s)" % (newest, stamp, why))


def cmd_verify(ckpt_dir, g4d_dir, versions):
    bad = []
    for v in [int(x.lstrip("v")) for x in versions.split(",")]:
        name = "ckpt_mp0_v%d.tar" % v
        try:
            r, g = read(os.path.join(ckpt_dir, name)), read(os.path.join(g4d_dir, name))
        except Exception as exc:  # noqa: BLE001
            bad.append("v%d unreadable: %r" % (v, exc))
            continue
        same_lr = (len(r["lrs"]) == len(g["lrs"]) and len(r["lrs"]) > 0
                   and all(abs(a - b) <= 1e-12 + 1e-9 * abs(b) for a, b in zip(r["lrs"], g["lrs"])))
        line = "v%d epoch=%s iters=%s lr=%s ema=%d | G4D iters=%s lr=%s" % (
            v, r["epoch"], r["iters"], ",".join("%.6e" % x for x in r["lrs"]), r["ema"],
            g["iters"], ",".join("%.6e" % x for x in g["lrs"]))
        print(line)
        if r["epoch"] != v + 1 or not r["ema"] or r["iters"] != g["iters"] \
                or r["iters"] != ITERS_PER_EPOCH * (v + 1) or not same_lr:
            bad.append("v%d" % v)
    if bad:
        print("ERROR CKPT_VERIFY_FAILED %s" % " ".join(bad))
        return 1
    print("CKPT_VERIFY_OK versions=%s" % versions)
    return 0


def committed_weights(yaml_path):
    """The channel_weights list of the committed config, without yaml (one flow-style line)."""
    text = open(yaml_path).read()
    found = re.findall(r"^\s*channel_weights:\s*(\[\[.*\]\])\s*$", text, re.M)
    if len(found) != 1:
        raise ValueError("expected one explicit channel_weights line in %s, found %d" % (yaml_path, len(found)))
    return json.loads(found[0])[0]


def cmd_config(run_json, g4d_json, arm, weights_yaml, epochs):
    run, g4d = json.load(open(run_json)), json.load(open(g4d_json))
    keys = sorted(set(run) | set(g4d))
    differ = [k for k in keys if run.get(k, "<absent>") != g4d.get(k, "<absent>")]
    unexpected = [k for k in differ if k not in ALLOWED_TO_DIFFER | {"losses", "seed"}]
    problems = list(unexpected)
    if run.get("max_epochs") != int(epochs):
        problems.append("max_epochs=%s" % run.get("max_epochs"))
    if arm == "bprime":
        want = [dict(g4d["losses"][0], channel_weights=[committed_weights(weights_yaml)])]
        if run.get("losses") != want:
            problems.append("losses")
        if "seed" in run:
            problems.append("seed present")
    else:
        if run.get("losses") != g4d.get("losses"):
            problems.append("losses")
        if run.get("seed") != 1:
            problems.append("seed=%s" % run.get("seed"))
    print("CONFIG_PARITY arm=%s differing=%s" % (arm, differ))
    if problems:
        print("ERROR CONFIG_PARITY_FAILED %s" % problems)
        return 1
    print("CONFIG_PARITY_OK arm=%s" % arm)
    return 0


def cmd_weights(record_json, arm, weights_yaml):
    rec = json.load(open(record_json))
    got = rec["weights"]
    if arm == "control":
        ok = len(got) == 99 and max(got) == min(got)
    else:
        want = committed_weights(weights_yaml)
        ok = len(got) == len(want) == 99 and max(abs(g - w) / w for g, w in zip(got, want)) < 1e-6
    print("TRAIN_LOSS_WEIGHTS arm=%s n=%d sha256_f32=%s" % (arm, len(got), rec.get("sha256_f32")))
    if not ok:
        print("ERROR TRAIN_LOSS_WEIGHTS_WRONG arm=%s" % arm)
        return 1
    print("TRAIN_LOSS_WEIGHTS_OK arm=%s" % arm)
    return 0


def cmd_segments(arm, epochs, final_verified, *logs):
    """Continuity over the run's per-start logs (<run>.before_*.log plus <run>.log).

    makani logs 'Epoch N summary' after saving that epoch's checkpoint, so a start without a summary never
    left a complete checkpoint behind, and the next start may legitimately begin fresh. Once any start has
    trained, every later start that trains must resume and reload the EMA shadow. A start that resumed
    must reload the EMA whatever came before. No start may warn that the EMA shadow was re-seeded.
    """
    segs = sorted((p for p in logs if os.path.isfile(p)), key=os.path.getmtime)
    if not segs:
        print("ERROR SEGMENTS_NONE")
        return 1
    problems, trained_before, summarised = [], False, False
    for i, p in enumerate(segs):
        text = open(p, errors="replace").read()
        trained = re.search(r"INFO:root:Epoch \d+ summary:", text) is not None
        resumed = "Resuming from checkpoint" in text
        ema_ok = "EMA resume: loaded shadow" in text
        ema_bad = re.search(r"EMA resume: (checkpoint|ema_config mismatch)", text) is not None
        seeded = re.search(r"TRAINING_SEED (\d+) ", text)
        summarised |= "INFO:root:Epoch %s summary:" % epochs in text
        print("SEGMENT %d %s trained=%d resumed=%d ema_loaded=%d ema_warning=%d seed=%s" % (
            i, os.path.basename(p), trained, resumed, ema_ok, ema_bad, seeded.group(1) if seeded else "-"))
        if i == 0 and resumed:
            problems.append("first start resumed from an existing checkpoint")
        if trained and trained_before and not resumed:
            problems.append("start %d trained from scratch after an earlier start had trained" % i)
        if resumed and trained and not ema_ok:
            problems.append("start %d resumed without reloading the EMA" % i)
        if ema_bad:
            problems.append("start %d re-seeded the EMA shadow" % i)
        if arm == "control" and trained and not (seeded and seeded.group(1) == "1"):
            problems.append("start %d has no TRAINING_SEED 1" % i)
        if arm == "bprime" and seeded:
            problems.append("start %d is seeded" % i)
        trained_before |= trained
    if not summarised and final_verified != "1":
        problems.append("no 'Epoch %s summary' in any start" % epochs)
    if not trained_before:
        problems.append("no start trained")
    if problems:
        print("ERROR SEGMENTS_FAILED %s" % problems)
        return 1
    print("SEGMENTS_OK arm=%s starts=%d final_verified=%s" % (arm, len(segs), final_verified))
    return 0


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    try:
        if cmd == "newest" and len(args) == 2:
            return cmd_newest(*args)
        if cmd == "verify" and len(args) == 3:
            return cmd_verify(*args)
        if cmd == "config" and len(args) == 5:
            return cmd_config(*args)
        if cmd == "weights" and len(args) == 3:
            return cmd_weights(*args)
        if cmd == "segments" and len(args) >= 4:
            return cmd_segments(*args)
    except Exception as exc:  # noqa: BLE001 -- one greppable line, never a bare traceback
        print("ERROR BPRIME_CHECK_%s: %r" % (cmd.upper(), exc))
        return 2
    print("ERROR BPRIME_CHECK_USAGE: %s" % " ".join(argv))
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
