"""Self-test of bprime_ckpt_check.py under the interpreter the training wrapper uses (/usr/bin/python3,
stdlib only). Reads G4D's real checkpoints and config (read-only; nothing in G4D's run dir is renamed: the
quarantine cases use symlinks and fabricated files in a temp dir) and the G0 smoke records.

    /usr/bin/python3 selftest_bprime_ckpt_check.py <bprime config yaml> <G0 job id>   -> CHECKER_SELFTEST_OK
"""
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CHK = os.path.join(HERE, "bprime_ckpt_check.py")
R = "/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/e3sm_mn_scaling/"
G4D = R + "f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4"
sys.path.insert(0, HERE)
import bprime_ckpt_check as bc  # noqa: E402


def run(*args):
    p = subprocess.run([sys.executable, CHK] + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    print("$ %s rc=%d\n  %s" % (args[0], p.returncode, p.stdout.strip().replace("\n", "\n  ")))
    return p.returncode


def expect(rc, *args):
    got = run(*args)
    if got != rc:
        print("ERROR SELFTEST %s: rc %d, want %d" % (args[0], got, rc))
        sys.exit(1)


def touch_later(path):
    time.sleep(0.05)
    os.utime(path, None)


def main(cfg, g0):
    tmp = tempfile.mkdtemp(prefix="bprime_ck_")
    try:
        # verify: G4D against itself at the prereg epochs
        expect(0, "verify", G4D + "/training_checkpoints", G4D + "/training_checkpoints", "v15,v35,v42")
        # newest: healthy symlinks; a truncated file is quarantined; a second bad file stops
        ck = os.path.join(tmp, "ck")
        os.mkdir(ck)
        for v in (41, 42):
            os.symlink(G4D + "/training_checkpoints/ckpt_mp0_v%d.tar" % v, os.path.join(ck, "ckpt_mp0_v%d.tar" % v))
        expect(0, "newest", ck, "S0")
        with open(os.path.join(ck, "ckpt_mp0_v43.tar"), "wb") as f:
            f.write(b"PK\x03\x04truncated")
        touch_later(os.path.join(ck, "ckpt_mp0_v43.tar"))
        expect(0, "newest", ck, "S1")
        assert os.path.exists(os.path.join(ck, "ckpt_mp0_v43.tar.bad_S1"))
        for v in (43, 44):
            with zipfile.ZipFile(os.path.join(ck, "ckpt_mp0_v%d.tar" % v), "w") as z:
                z.writestr("archive/data.pkl", pickle.dumps({"epoch": v + 1, "iters": 1}))
            touch_later(os.path.join(ck, "ckpt_mp0_v%d.tar" % v))
        expect(2, "newest", ck, "S2")
        # newest: a lone damaged v0 (preempted inside the first save) -> quarantined, fresh start
        ck0 = os.path.join(tmp, "ck0")
        os.mkdir(ck0)
        with open(os.path.join(ck0, "ckpt_mp0_v0.tar"), "wb") as f:
            f.write(b"PK\x03\x04truncated")
        expect(0, "newest", ck0, "S3")
        assert os.listdir(ck0) == ["ckpt_mp0_v0.tar.bad_S3"], os.listdir(ck0)
        # config parity
        g = json.load(open(G4D + "/config.json"))
        good = dict(g, max_epochs=43, resuming=False, experiment_dir="/x", checkpoint_path="/x/c",
                    best_checkpoint_path="/x/b", wandb_dir="/x", _yaml_filename="/x.yaml")
        good["losses"] = [dict(g["losses"][0], channel_weights=[bc.committed_weights(cfg)])]
        json.dump(good, open(os.path.join(tmp, "bp.json"), "w"))
        ctl = dict(good, losses=g["losses"], seed=1)
        json.dump(ctl, open(os.path.join(tmp, "ctl.json"), "w"))
        expect(0, "config", os.path.join(tmp, "bp.json"), G4D + "/config.json", "bprime", cfg, "43")
        expect(0, "config", os.path.join(tmp, "ctl.json"), G4D + "/config.json", "control", cfg, "43")
        expect(1, "config", os.path.join(tmp, "ctl.json"), G4D + "/config.json", "bprime", cfg, "43")
        expect(1, "config", os.path.join(tmp, "bp.json"), G4D + "/config.json", "bprime", cfg, "63")
        drift = dict(good, optimizer_beta2=0.999)
        json.dump(drift, open(os.path.join(tmp, "drift.json"), "w"))
        expect(1, "config", os.path.join(tmp, "drift.json"), G4D + "/config.json", "bprime", cfg, "43")
        # weights records from the G0 smokes
        expect(0, "weights", R + "smoke_bprime_%s/loss_channel_weights.json" % g0, "bprime", cfg)
        expect(0, "weights", R + "smoke_control_%s/loss_channel_weights.json" % g0, "control", cfg)
        expect(1, "weights", R + "smoke_control_%s/loss_channel_weights.json" % g0, "bprime", cfg)
        # segments on fabricated logs
        ep = "x 0: INFO:root:Epoch %d summary:\n"
        resume = "Resuming from checkpoint /x in legacy mode\nEMA resume: loaded shadow from /x (step=1, best_ema_loss=1).\n"

        def logs(*bodies):
            paths = []
            for i, body in enumerate(bodies):
                p = os.path.join(tmp, "seg%d_%d.log" % (len(os.listdir(tmp)), i))
                open(p, "w").write(body)
                touch_later(p)
                paths.append(p)
            return paths
        expect(0, "segments", "bprime", "2", "0", *logs(ep % 1, resume + ep % 2))
        expect(0, "segments", "bprime", "2", "0", *logs(ep % 1, "started, preempted before any epoch\n", resume + ep % 2))
        expect(1, "segments", "bprime", "2", "0", *logs(ep % 1, "Resuming from checkpoint /x\n" + ep % 2))
        expect(1, "segments", "bprime", "2", "0", *logs(ep % 1, resume + "EMA resume: checkpoint /x missing ema_state\n" + ep % 2))
        expect(1, "segments", "bprime", "2", "0", *logs(resume + ep % 1 + ep % 2))
        expect(1, "segments", "bprime", "3", "0", *logs(ep % 1, resume + ep % 2))
        seed = "TRAINING_SEED 1 (weight init + sampler shuffle)\n"
        expect(0, "segments", "control", "2", "0", *logs(seed + ep % 1, seed + resume + ep % 2))
        expect(1, "segments", "control", "2", "0", *logs(seed + ep % 1, resume + ep % 2))
        expect(1, "segments", "bprime", "1", "0", *logs(seed + ep % 1))
        # the first start preempted before its first save: the next start is legitimately fresh
        expect(0, "segments", "bprime", "2", "0", *logs("started, preempted before any epoch\n", ep % 1 + ep % 2))
        expect(0, "segments", "bprime", "2", "0", *logs("pre\n", "pre\n", ep % 1, resume + ep % 2))
        # ...but a fresh start after a start that HAD trained is a silent restart from scratch
        expect(1, "segments", "bprime", "2", "0", *logs(ep % 1, ep % 2))
        # a start that resumed (after an untrained start that saved v0 before its summary) needs its EMA
        expect(0, "segments", "bprime", "2", "0", *logs("saved v0, killed before the summary\n", resume + ep % 2))
        expect(1, "segments", "bprime", "2", "0", *logs("saved v0, killed before the summary\n",
                                                         "Resuming from checkpoint /x\n" + ep % 2))
        # a run finished by an earlier start, verified by the wrapper: no final summary needed
        expect(0, "segments", "bprime", "3", "1", *logs(ep % 1, resume + ep % 2))
        expect(1, "segments", "bprime", "3", "0", *logs(ep % 1, resume + ep % 2))
    finally:
        shutil.rmtree(tmp)
    print("CHECKER_SELFTEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
