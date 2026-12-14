#!/usr/bin/env python3
"""all_experiments.py — every makani 30-year rollout experiment on one scale (the user, 2026-12-14). Descriptive.

    all_experiments.py --out-dir <dir> [--workers 8]          PASS = ALL_EXPERIMENTS_OK

Each experiment's 8 rollouts are paired, start date by start date, with the reference experiment rolled on the same
dates. The reference is the best model before the E-route retrains: dry-air mass kept fixed in training, Z3 l15-l17
recomputed from temperature during rollouts, epoch 40 (code names T1Z40 on the standard dates, T1Z40N on the
alternative dates). The pairing and the per-channel class use longroll_compare.paired, the same arithmetic as every
earlier comparison. Gate A0: each experiment's recomputed member-median annual error reproduces its results.json
(longroll_compare.repro <= 1e-3). Per-member annual errors are cached in <out>/cache/ so re-plots are cheap.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

S = Path("/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_eval/longroll_2026-11-11")
sys.path.insert(0, str(S))
import longroll_analyze as la  # noqa: E402
import longroll_compare as lc  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# The catalogue. One row per 30-year experiment: code name (directory), date set, family, and what it changed, in the
# five dimensions that ever varied. Every run uses the same 105 inputs / 99 outputs unless "inputs" says otherwise.
DRY_TRAIN = "kept fixed during training"
DRY_ROLL = "corrected only during rollouts"
Z_LEARN = "all 18 levels learned"
Z_INF = "l15-l17 recomputed from temperature during rollouts"
Z_TRAIN = "l15-l17 recomputed from temperature during training and rollouts"
Z_T2 = "l13-l17 recomputed during rollouts from temperature, surface pressure and moisture"
Z_T2B = "l15-l17 recomputed during rollouts from temperature, surface pressure and moisture"
Z_T2C = "l13-l14 from temperature, surface pressure and moisture; l15-l17 from temperature (rollouts)"
W_EQ = "equal"
W_SLOW = "favour slowly changing channels (capped)"
W_FLOOR5 = "half equal, half slowly-changing"
W_FLOOR1 = "slowly-changing, 1% floor"
W_ACE_LIT = "ACE2 emulator's rule, as published"
W_ACE_CORE = "ACE2 emulator's rule on core state channels only"
IN_ALL = "all"
IN_SFC = "hidden: 2-m temperature, 2-m humidity, sea-level pressure, column water vapour"
IN_FLX = "hidden: net solar flux at model top and at top of atmosphere"


def X(code, dates, family, label, dry, z3, weights, inputs, training):
    return dict(code=code, dates=dates, family=family, label=label, dry=dry, z3=z3, weights=weights, inputs=inputs,
                training=training)


COS = "cosine learning-rate cycles (restart every 20 epochs)"
EXPS = [
    # -- dry-air in training, Z3 learned (the November baseline family) ---------------------------------------------
    X("G4D16", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, epoch 16 (first 30-yr baseline)",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "epoch 16; " + COS),
    X("G4D36", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, epoch 36",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "epoch 36; " + COS),
    X("G4D40", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, epoch 40",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "epoch 40; " + COS),
    X("G4D43", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, epoch 43",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "epoch 43; " + COS),
    X("C43", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, epoch 43, repeat of the epoch 36-43 training",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "resumed at epoch 36, same cosine schedule to 43"),
    X("S1_16", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, second seed, epoch 16",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "independent training run (seed 1), epoch 16"),
    X("S1_36", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, second seed, epoch 36",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "independent training run (seed 1), epoch 36"),
    X("BP16", "standard", "Dry-air in training, Z3 learned", "Dry-air in training, slow-channel loss weights, epoch 16",
      DRY_TRAIN, Z_LEARN, W_SLOW, IN_ALL, "epoch 16 (this run diverged at epoch 24)"),
    X("G4E15fix", "standard", "Dry-air in rollouts only, Z3 learned", "Dry-air in rollouts only, epoch 15",
      DRY_ROLL, Z_LEARN, W_EQ, IN_ALL, "epoch 15; " + COS),
    # -- dry-air in training, Z3 l15-17 recomputed during rollouts (the previous best family) -----------------------
    X("T1D15", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 15",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 15; " + COS),
    X("T1D23", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 23",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 23 (end of the first cycle)"),
    X("T1Z32", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 32",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 32; " + COS),
    X("T1Z35", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 35",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 35; " + COS),
    X("T1Z36", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 36",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 36; " + COS),
    X("T1Z37", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 37",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 37; " + COS),
    X("T1Z40", "standard", "Dry-air in training, Z3 fixed in rollouts",
      "REFERENCE: dry-air in training, Z3 fixed in rollouts, epoch 40",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 40; " + COS),
    X("T1Z43", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 43",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 43 (end of the second cycle)"),
    X("T1Z56", "standard", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 56",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 56; " + COS),
    X("T1S36", "standard", "Dry-air in training, Z3 fixed in rollouts",
      "Dry-air in training, Z3 fixed in rollouts, second seed, epoch 36",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "independent training run (seed 1), epoch 36"),
    X("T1B16", "standard", "Dry-air in training, Z3 fixed in rollouts",
      "Dry-air in training, Z3 fixed in rollouts, slow-channel loss weights, epoch 16",
      DRY_TRAIN, Z_INF, W_SLOW, IN_ALL, "epoch 16 of the slow-channel-weights run"),
    X("T1C43", "standard", "Learning-rate schedule tests (Z3 fixed in rollouts)",
      "Z3 fixed in rollouts, epoch 43, repeat of the epoch 36-43 training",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "resumed at epoch 36, same cosine schedule to 43"),
    X("T1K43", "standard", "Learning-rate schedule tests (Z3 fixed in rollouts)",
      "Z3 fixed in rollouts, constant high learning rate after epoch 36, epoch 43",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "resumed at epoch 36, constant learning rate 5.5e-4 to 43"),
    X("T1K56", "standard", "Learning-rate schedule tests (Z3 fixed in rollouts)",
      "Z3 fixed in rollouts, constant high learning rate after epoch 36, epoch 56",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "resumed at epoch 36, constant learning rate 5.5e-4 to 56"),
    X("T1L43", "standard", "Learning-rate schedule tests (Z3 fixed in rollouts)",
      "Z3 fixed in rollouts, constant low learning rate after epoch 36, epoch 43",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "resumed at epoch 36, constant learning rate 1e-4 to 43"),
    X("T1L56", "standard", "Learning-rate schedule tests (Z3 fixed in rollouts)",
      "Z3 fixed in rollouts, constant low learning rate after epoch 36, epoch 56",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "resumed at epoch 36, constant learning rate 1e-4 to 56"),
    X("T1E15", "standard", "Dry-air in rollouts only, Z3 fixed in rollouts",
      "Dry-air in rollouts only, Z3 fixed in rollouts, epoch 15",
      DRY_ROLL, Z_INF, W_EQ, IN_ALL, "epoch 15; " + COS),
    X("T1E23", "standard", "Dry-air in rollouts only, Z3 fixed in rollouts",
      "Dry-air in rollouts only, Z3 fixed in rollouts, epoch 23",
      DRY_ROLL, Z_INF, W_EQ, IN_ALL, "epoch 23 (end of the first cycle)"),
    # -- other Z3 recomputation formulas (rollouts only, on the epoch-36 model) -------------------------------------
    X("T2D36", "standard", "Other Z3 recomputation formulas", "Z3 l13-l17 recomputed with pressure and moisture, epoch 36",
      DRY_TRAIN, Z_T2, W_EQ, IN_ALL, "epoch 36; " + COS),
    X("T2bD36", "standard", "Other Z3 recomputation formulas", "Z3 l15-l17 recomputed with pressure and moisture, epoch 36",
      DRY_TRAIN, Z_T2B, W_EQ, IN_ALL, "epoch 36; " + COS),
    X("T2cD36", "standard", "Other Z3 recomputation formulas", "Z3 l13-l14 with pressure and moisture, l15-l17 from temperature, epoch 36",
      DRY_TRAIN, Z_T2C, W_EQ, IN_ALL, "epoch 36; " + COS),
    # -- loss-weight fine-tunes (2 epochs from the epoch-40 dry-air model, Z3 l15-17 recomputed in training) --------
    X("D-floor0-hooktrain-e40-ft2", "standard", "Loss-weight fine-tunes",
      "Fine-tune, equal weights (control for the weight tests)",
      DRY_TRAIN, Z_TRAIN, W_EQ, IN_ALL, "2 extra epochs from epoch 40, constant learning rate 1e-4"),
    X("D-floor0p5-hooktrain-e40-ft2", "standard", "Loss-weight fine-tunes", "Fine-tune, half equal / half slow-channel weights",
      DRY_TRAIN, Z_TRAIN, W_FLOOR5, IN_ALL, "2 extra epochs from epoch 40, constant learning rate 1e-4"),
    X("D-floor1-hooktrain-e40-ft2", "standard", "Loss-weight fine-tunes", "Fine-tune, slow-channel weights",
      DRY_TRAIN, Z_TRAIN, W_FLOOR1, IN_ALL, "2 extra epochs from epoch 40, constant learning rate 1e-4"),
    X("D-ace2lit-hooktrain-e40-ft2", "standard", "Loss-weight fine-tunes", "Fine-tune, ACE2's weighting rule as published",
      DRY_TRAIN, Z_TRAIN, W_ACE_LIT, IN_ALL, "2 extra epochs from epoch 40, constant learning rate 1e-4"),
    X("D-ace2core-hooktrain-e40-ft2", "standard", "Loss-weight fine-tunes", "Fine-tune, ACE2's rule on core channels only",
      DRY_TRAIN, Z_TRAIN, W_ACE_CORE, IN_ALL, "2 extra epochs from epoch 40, constant learning rate 1e-4"),
    # -- December retrains from scratch: dry-air in rollouts, Z3 l15-17 recomputed in training -----------------------
    X("E-eq-hooktrain-e15", "standard", "New retrains: Z3 fixed in training", "New retrain, all inputs, epoch 15",
      DRY_ROLL, Z_TRAIN, W_EQ, IN_ALL, "new 40-epoch training from scratch (seed 1), epoch 15"),
    X("E-eq-hooktrain-sfcdiag-e15", "standard", "New retrains: Z3 fixed in training",
      "New retrain, surface inputs hidden, epoch 15",
      DRY_ROLL, Z_TRAIN, W_EQ, IN_SFC, "new 40-epoch training from scratch (seed 1), epoch 15"),
    X("E-eq-hooktrain-fluxdiag-e15", "standard", "New retrains: Z3 fixed in training",
      "New retrain, flux inputs hidden, epoch 15",
      DRY_ROLL, Z_TRAIN, W_EQ, IN_FLX, "new 40-epoch training from scratch (seed 1), epoch 15"),
    # -- alternative start dates -------------------------------------------------------------------------------------
    X("T1Z40N", "alternative", "Dry-air in training, Z3 fixed in rollouts",
      "REFERENCE: dry-air in training, Z3 fixed in rollouts, epoch 40",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 40; " + COS),
    X("T1Z36N", "alternative", "Dry-air in training, Z3 fixed in rollouts", "Dry-air in training, Z3 fixed in rollouts, epoch 36",
      DRY_TRAIN, Z_INF, W_EQ, IN_ALL, "epoch 36; " + COS),
    X("G4D40N", "alternative", "Dry-air in training, Z3 learned", "Dry-air in training, epoch 40",
      DRY_TRAIN, Z_LEARN, W_EQ, IN_ALL, "epoch 40; " + COS),
    X("T1E15N", "alternative", "Dry-air in rollouts only, Z3 fixed in rollouts",
      "Dry-air in rollouts only, Z3 fixed in rollouts, epoch 15",
      DRY_ROLL, Z_INF, W_EQ, IN_ALL, "epoch 15; " + COS),
    X("E-eq-hooktrain-e40N", "alternative", "New retrains: Z3 fixed in training", "New retrain, all inputs, epoch 40",
      DRY_ROLL, Z_TRAIN, W_EQ, IN_ALL, "new 40-epoch training from scratch (seed 1), final epoch"),
    X("E-eq-hooktrain-sfcdiag-e40N", "alternative", "New retrains: Z3 fixed in training",
      "New retrain, surface inputs hidden, epoch 40",
      DRY_ROLL, Z_TRAIN, W_EQ, IN_SFC, "new 40-epoch training from scratch (seed 1), final epoch"),
    X("E-eq-hooktrain-fluxdiag-e40N", "alternative", "New retrains: Z3 fixed in training",
      "New retrain, flux inputs hidden, epoch 40",
      DRY_ROLL, Z_TRAIN, W_EQ, IN_FLX, "new 40-epoch training from scratch (seed 1), final epoch"),
]
REF = {"standard": "T1Z40", "alternative": "T1Z40N"}
TITLES = {'G4D16': 'Dry air fixed in training, all Z3 levels learned, epoch 16', 'G4D36': 'Dry air fixed in training, all Z3 levels learned, epoch 36', 'G4D40': 'Dry air fixed in training, all Z3 levels learned, epoch 40', 'G4D43': 'Dry air fixed in training, all Z3 levels learned, epoch 43', 'C43': 'Dry air fixed in training, all Z3 levels learned, epoch 43, epochs 36-43 retrained (repeat)', 'S1_16': 'Dry air fixed in training, all Z3 levels learned, epoch 16, second training run', 'S1_36': 'Dry air fixed in training, all Z3 levels learned, epoch 36, second training run', 'BP16': 'Dry air fixed in training, all Z3 levels learned, slow-field loss weights, epoch 16', 'G4E15fix': 'Dry air corrected in rollouts, all Z3 levels learned, epoch 15', 'T1D15': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15', 'T1D23': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 23', 'T1Z32': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 32', 'T1Z35': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 35', 'T1Z36': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36', 'T1Z37': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 37', 'T1Z40': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best)', 'T1Z43': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43', 'T1Z56': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56', 'T1S36': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36, second training run', 'T1B16': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, slow-field loss weights, epoch 16', 'T1C43': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, epochs 36-43 retrained (repeat)', 'T1K43': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant high learning rate after epoch 36', 'T1K56': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant high learning rate after epoch 36', 'T1L43': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant low learning rate after epoch 36', 'T1L56': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant low learning rate after epoch 36', 'T1E15': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15', 'T1E23': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 23', 'T2D36': 'Dry air fixed in training, lowest five Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36', 'T2bD36': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36', 'T2cD36': 'Dry air fixed in training, Z3 levels 13-14 from temperature, pressure and moisture, levels 15-17 from temperature, epoch 36', 'D-floor0-hooktrain-e40-ft2': 'Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights', 'D-floor0p5-hooktrain-e40-ft2': 'Epoch-40 model fine-tuned 2 more epochs, loss weights half equal and half slow-field', 'D-floor1-hooktrain-e40-ft2': 'Epoch-40 model fine-tuned 2 more epochs, slow-field loss weights', 'D-ace2lit-hooktrain-e40-ft2': "Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's loss weights as published", 'D-ace2core-hooktrain-e40-ft2': "Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's weights on core state fields only", 'E-eq-hooktrain-e15': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15', 'E-eq-hooktrain-sfcdiag-e15': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 15', 'E-eq-hooktrain-fluxdiag-e15': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 15', 'T1Z40N': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best)', 'T1Z36N': 'Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36', 'G4D40N': 'Dry air fixed in training, all Z3 levels learned, epoch 40', 'T1E15N': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15', 'E-eq-hooktrain-e40N': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40', 'E-eq-hooktrain-sfcdiag-e40N': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 40', 'E-eq-hooktrain-fluxdiag-e40N': 'Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 40'}
for _x in EXPS:
    _x["label"] = TITLES[_x["code"]]

FAMILY_ORDER = ["Dry-air in training, Z3 learned", "Dry-air in rollouts only, Z3 learned",
                "Dry-air in training, Z3 fixed in rollouts", "Dry-air in rollouts only, Z3 fixed in rollouts",
                "Learning-rate schedule tests (Z3 fixed in rollouts)", "Other Z3 recomputation formulas",
                "Loss-weight fine-tunes", "New retrains: Z3 fixed in training"]
KEY = [("PS", "surface pressure"), ("PSL", "sea-level pressure"), ("TREFHT", "2-m temperature"),
       ("RHREFHT", "2-m humidity"), ("TMQ", "column water vapour"), ("PRECT", "precipitation"),
       ("FSNT", "net solar flux, model top"), ("T_l17", "temperature, lowest level"),
       ("U_l17", "east-west wind, lowest level"), ("Z3_l12", "height of level 12 (~500 hPa)"),
       ("Z3_l16", "height of level 16 (recomputed in most runs)"), ("U_l04", "east-west wind, level 4 (stratosphere)")]
# The overview shows ONE row per experiment: its best checkpoint against the previous best model on the same start
# dates. Best = lowest median change across the 99 fields; ties broken by fewer fields clearly worse. Repeats and
# second training runs are noise checks (study 6) and are left out, except the one second run that was simulated
# with the Z3 recomputation.
OVERVIEW = [
    ("Dry air fixed in training, all Z3 levels learned", ["G4D16", "G4D36", "G4D40", "G4D43"]),
    ("Dry air corrected in rollouts, all Z3 levels learned", ["G4E15fix"]),
    ("Dry air fixed in training, lowest three Z3 levels recomputed in rollouts (PREVIOUS BEST)", ["T1Z40"]),
    ("The same, second training run", ["T1S36"]),
    ("Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts", ["T1E15", "T1E23", "T1E15N"]),
    ("Slow-field loss weights from scratch, Z3 recomputed in rollouts", ["T1B16"]),
    ("Constant high learning rate after epoch 36", ["T1K43", "T1K56"]),
    ("Constant low learning rate after epoch 36", ["T1L43", "T1L56"]),
    ("Lowest five Z3 levels recomputed from temperature, pressure and moisture", ["T2D36"]),
    ("Lowest three Z3 levels recomputed from temperature, pressure and moisture", ["T2bD36"]),
    ("Z3 levels 13-14 from temperature, pressure and moisture; 15-17 from temperature", ["T2cD36"]),
    ("Fine-tune, equal loss weights", ["D-floor0-hooktrain-e40-ft2"]),
    ("Fine-tune, half equal / half slow-field loss weights", ["D-floor0p5-hooktrain-e40-ft2"]),
    ("Fine-tune, slow-field loss weights", ["D-floor1-hooktrain-e40-ft2"]),
    ("Fine-tune, the ACE2 emulator's loss weights as published", ["D-ace2lit-hooktrain-e40-ft2"]),
    ("Fine-tune, the ACE2 emulator's weights on core fields only", ["D-ace2core-hooktrain-e40-ft2"]),
    ("December retrain: dry air corrected in rollouts, Z3 recomputed in training", ["E-eq-hooktrain-e15", "E-eq-hooktrain-e40N"]),
    ("December retrain, surface inputs hidden", ["E-eq-hooktrain-sfcdiag-e15", "E-eq-hooktrain-sfcdiag-e40N"]),
    ("December retrain, flux inputs hidden", ["E-eq-hooktrain-fluxdiag-e15", "E-eq-hooktrain-fluxdiag-e40N"]),
]
CKPT = {"G4D16": "epoch 16", "G4D36": "epoch 36", "G4D40": "epoch 40", "G4D43": "epoch 43", "G4E15fix": "epoch 15",
        "T1Z40": "epoch 40", "T1S36": "epoch 36", "T1E15": "epoch 15", "T1E23": "epoch 23", "T1E15N": "epoch 15",
        "T1B16": "epoch 16", "T1K43": "epoch 43", "T1K56": "epoch 56", "T1L43": "epoch 43", "T1L56": "epoch 56",
        "T2D36": "epoch 36", "T2bD36": "epoch 36", "T2cD36": "epoch 36",
        "D-floor0-hooktrain-e40-ft2": "epoch 40 + 2", "D-floor0p5-hooktrain-e40-ft2": "epoch 40 + 2",
        "D-floor1-hooktrain-e40-ft2": "epoch 40 + 2", "D-ace2lit-hooktrain-e40-ft2": "epoch 40 + 2",
        "D-ace2core-hooktrain-e40-ft2": "epoch 40 + 2", "E-eq-hooktrain-e15": "epoch 15",
        "E-eq-hooktrain-e40N": "epoch 40", "E-eq-hooktrain-sfcdiag-e15": "epoch 15",
        "E-eq-hooktrain-sfcdiag-e40N": "epoch 40", "E-eq-hooktrain-fluxdiag-e15": "epoch 15",
        "E-eq-hooktrain-fluxdiag-e40N": "epoch 40"}


def best_rows(rows):
    """One row per OVERVIEW experiment: its best checkpoint (see OVERVIEW). Returns (row, label, considered)."""
    by = {r["code"]: r for r in rows}
    out = []
    for title, codes in OVERVIEW:
        def key(c):
            sm = summary(by[c])
            return (-1e9, 0) if sm is None else (sm["median"], sm["worse"])
        best = min(codes, key=key)
        r = by[best]
        lab = "%s — %s%s" % (title, CKPT[best], ", alternative dates" if r["dates"] != "standard" else "")
        out.append((r, lab, codes))
    return out


# One section per study in the read-out: (experiment, the experiment it is compared with), same start dates.
SECTIONS = [
    dict(id="s01_first_baseline", title="The first 30-year models: does the error keep growing, and which epoch is best?",
         pairs=[("G4D36", "G4D16"), ("G4D40", "G4D16"), ("G4D43", "G4D16")],
         series=["G4D16", "G4D36", "G4D43"], fields=["PS", "TREFHT", "Z3_l12", "U_l04"]),
    dict(id="s02_z3_hook", title="Recomputing the lowest three Z3 levels from temperature, versus letting the network predict them",
         pairs=[("T1Z36", "G4D36"), ("T1Z40", "G4D40"), ("T1Z43", "G4D43"), ("T1Z40N", "G4D40N"), ("T1E15", "G4E15fix")],
         series=["G4D40", "T1Z40"], fields=["PS", "Z3_l16", "TREFHT", "Z3_l12"]),
    dict(id="s03_z3_formula", title="Recomputing Z3 from temperature, surface pressure and moisture, instead of temperature alone",
         pairs=[("T2D36", "T1Z36"), ("T2bD36", "T1Z36"), ("T2cD36", "T1Z36")],
         series=["T1Z36", "T2D36", "T2cD36"], fields=["PS", "Z3_l14", "Z3_l16", "Z3_l12"]),
    dict(id="s04_epoch_scan", title="Which training epoch to keep once the lowest three Z3 levels are recomputed",
         pairs=[("T1D15", "T1Z40"), ("T1D23", "T1Z40"), ("T1Z32", "T1Z40"), ("T1Z35", "T1Z40"), ("T1Z36", "T1Z40"),
                ("T1Z37", "T1Z40"), ("T1Z43", "T1Z40"), ("T1Z56", "T1Z40"), ("T1Z36N", "T1Z40N")],
         series=None, fields=None),
    dict(id="s05_lr_schedule", title="Changing the learning-rate schedule after epoch 36",
         pairs=[("T1C43", "T1Z43"), ("T1K43", "T1Z43"), ("T1L43", "T1Z43"), ("T1K56", "T1Z56"), ("T1L56", "T1Z56")],
         series=None, fields=None),
    dict(id="s06_noise", title="How large is run-to-run noise? Second training runs and repeated training",
         pairs=[("S1_16", "G4D16"), ("S1_36", "G4D36"), ("T1S36", "T1Z36"), ("C43", "G4D43"), ("T1C43", "T1Z43")],
         series=None, fields=None),
    dict(id="s07_dry_air", title="Keeping dry-air mass fixed during training, versus correcting it only during rollouts",
         pairs=[("T1E15", "T1D15"), ("T1E23", "T1D23"), ("T1E15N", "T1Z40N")],
         series=["T1D15", "T1E15"], fields=["PS", "TREFHT", "U_l04", "U_l02"]),
    dict(id="s08_slow_weights", title="Loss weights that favour slowly changing fields, trained from scratch",
         pairs=[("BP16", "G4D16"), ("T1B16", "T1D15")],
         series=["G4D16", "BP16"], fields=["PS", "TREFHT", "TMQ", "FSNT"]),
    dict(id="s09_weight_finetunes", title="Fine-tuning the epoch-40 model with five different loss-weighting schemes",
         pairs=[("D-floor0-hooktrain-e40-ft2", "T1Z40"), ("D-floor0p5-hooktrain-e40-ft2", "D-floor0-hooktrain-e40-ft2"),
                ("D-floor1-hooktrain-e40-ft2", "D-floor0-hooktrain-e40-ft2"),
                ("D-ace2lit-hooktrain-e40-ft2", "D-floor0-hooktrain-e40-ft2"),
                ("D-ace2core-hooktrain-e40-ft2", "D-floor0-hooktrain-e40-ft2")],
         series=None, fields=None),
    dict(id="s10_retrain_z3_in_training", title="Retraining from scratch with the lowest three Z3 levels recomputed during training",
         pairs=[("E-eq-hooktrain-e40N", "T1Z40N"), ("E-eq-hooktrain-e15", "T1Z40"), ("E-eq-hooktrain-e15", "T1E15")],
         series=["T1Z40N", "E-eq-hooktrain-e40N"], fields=["PS", "TREFHT", "Z3_l12", "U_l04"]),
    dict(id="s11_hidden_inputs", title="Hiding surface or flux fields from the network's inputs",
         pairs=[("E-eq-hooktrain-sfcdiag-e40N", "E-eq-hooktrain-e40N"), ("E-eq-hooktrain-fluxdiag-e40N", "E-eq-hooktrain-e40N"),
                ("E-eq-hooktrain-sfcdiag-e15", "E-eq-hooktrain-e15"), ("E-eq-hooktrain-fluxdiag-e15", "E-eq-hooktrain-e15")],
         series=["E-eq-hooktrain-e40N", "E-eq-hooktrain-sfcdiag-e40N", "E-eq-hooktrain-fluxdiag-e40N"],
         fields=["TREFHT", "RHREFHT", "PS", "U_l04"]),
]
FIELD_NAME = {"PS": "surface pressure", "PSL": "sea-level pressure", "TREFHT": "2-m temperature",
              "RHREFHT": "2-m relative humidity", "TMQ": "column water vapour", "PRECT": "precipitation",
              "FSNT": "net solar flux at model top", "T_l17": "temperature, lowest level",
              "U_l17": "east-west wind, lowest level", "Z3_l12": "height of level 12 (about 500 hPa)",
              "Z3_l14": "height of level 14 (about 700 hPa)", "Z3_l16": "height of level 16 (about 925 hPa)",
              "U_l04": "east-west wind, level 4 (stratosphere)", "U_l02": "east-west wind, level 2 (stratosphere)"}
SPAN = la.FINAL
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]          # dataviz categorical slots 1-3 (validated all-pairs, light mode)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, RED, MID = "#2a78d6", "#e34948", "#f0efec"


def arm_dir(code):
    return S if code == "G4D16" else S / code      # the first 30-yr baseline wrote next to the scripts


def climate():
    tw = np.load(la.PAPERSTYLE / "truth_windows.npz")
    names = [str(c) for c in tw["channel_names"]]
    w = la.swp.area_weights(np.asarray(tw["lat"], np.float64))
    meta = json.load(open(la.PACK / "metadata" / "data.json"))
    pack = list(meta["coords"]["channel"])
    C = np.load(la.PACK / "stats" / "time_means.npy")[0][[pack.index(n) for n in names]].astype(np.float64)
    return names, C, w


def load_one(job):
    code, cache, C, w, names = job
    f = Path(cache) / (code + ".npz")
    if f.exists():
        z = np.load(f)
        return code, list(z["members"]), z["E"], float(z["repro"]), [int(x) for x in z["unstable"]]
    res, mem, E = lc.load_arm(code, arm_dir(code), C, w)
    rep = lc.repro(res, E, names)
    unstable = [int(max(m.get("channels_past_3x") or [0]) > 0) for m in res["R1_survival"]["members"]]
    np.savez(f, members=np.array(mem), E=E, repro=rep, unstable=np.array(unstable))
    return code, mem, E, rep, unstable


def describe(x):
    parts = ["dry-air mass %s" % x["dry"], "Z3: %s" % x["z3"], "loss weights: %s" % x["weights"],
             "inputs: %s" % x["inputs"], x["training"]]
    return "; ".join(parts)


def analyse(names, data):
    yrs = np.asarray(la.YEARS)
    sel = (yrs >= SPAN[0]) & (yrs <= SPAN[1])
    sc = lc.scale(names)
    out = []
    for x in EXPS:
        mem, E, rep, unstable = data[x["code"]]
        ref = REF[x["dates"]]
        rmem, RE = data[ref][0], data[ref][1]
        if [m[-2:] for m in mem] != [m[-2:] for m in rmem]:
            raise ValueError("PAIRING %s vs %s" % (x["code"], ref))
        level = {c: float(np.nanmedian(np.nanmean(E[:, sel, i], axis=1)) * sc[i]) for i, c in enumerate(names)}
        if x["code"] == ref:
            pair = None
        else:
            pair = {c: lc.paired(E[:, :, i], RE[:, :, i], sel) for i, c in enumerate(names)}
        out.append(dict(x, ref=ref, repro=rep, n_unstable=int(sum(unstable)), level=level, pair=pair))
    return out


def summary(r):
    if r["pair"] is None:
        return None
    m = np.array([v["mean"] for v in r["pair"].values()])
    cls = [v["cls"] for v in r["pair"].values()]
    return dict(median=float(np.median(m)) * 100, better=cls.count("LOWER"), worse=cls.count("HIGHER"),
                same=len(cls) - cls.count("LOWER") - cls.count("HIGHER"))


def ordered(rows):
    key = {f: i for i, f in enumerate(FAMILY_ORDER)}
    return sorted(rows, key=lambda r: (r["dates"] != "standard", key[r["family"]], EXPS.index(
        next(x for x in EXPS if x["code"] == r["code"]))))


def fig_overview(rows, path):
    items = []
    for r, lab, _ in best_rows(rows):
        sm = summary(r)
        if sm is None:
            items.append((lab, None, "", 0))
        else:
            items.append((lab, sm["median"], "%d better / %d worse" % (sm["better"], sm["worse"]), r["n_unstable"]))
    fig, ax = plt.subplots(figsize=(17, 0.42 * len(items) + 1.4))
    change_panel(ax, items, "median change in 30-year error across the 99 fields vs the previous best model on the "
                            "same start dates, final decade 2065-74 (%)   |   left of 0 = better")
    fig.subplots_adjust(left=0.45, right=0.74, top=0.98, bottom=0.11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_heatmap(rows, path):
    best = best_rows(rows)
    rows = [b[0] for b in best]
    labels = [b[1] for b in best]
    M = np.full((len(rows), len(KEY)), np.nan)
    sig = np.zeros_like(M, bool)
    for i, r in enumerate(rows):
        for j, (c, _) in enumerate(KEY):
            if r["pair"] is not None:
                M[i, j] = r["pair"][c]["mean"] * 100
                sig[i, j] = r["pair"][c]["cls"] in ("LOWER", "HIGHER")
            else:
                M[i, j] = 0.0
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])
    lim = 60.0
    fig, ax = plt.subplots(figsize=(15, 0.4 * len(rows) + 2.6))
    ax.imshow(np.clip(M, -lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(KEY)):
            if rows[i]["pair"] is None:
                txt, col = "ref", INK2
            else:
                v = M[i, j]
                txt = ("%+.0f" % v) if abs(v) < 10000 else ">+9999"
                col = INK if sig[i, j] else "#9a9993"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=col)
    ax.set_xticks(range(len(KEY)))
    ax.set_xticklabels([n for _, n in KEY], rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.tick_params(colors=INK2, length=0)
    ax.set_title("Change in 30-year error vs the previous best model on the same start dates, key fields (%), final "
                 "decade 2065-74.\nBlue = better, red = worse (colour clipped at ±60%). Dark numbers = clear change "
                 "(95% CI excludes 0); grey = no clear change.", fontsize=9, color=INK, loc="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


CLIP = 25.0                                        # % axis limit for change plots; off-scale values are labelled


def unit(ch):
    if ch in la.UNIT:
        return la.UNIT[ch][1]
    for pre, u in (("Z3_", "m"), ("U_", "m/s"), ("V_", "m/s"), ("T_", "K"), ("RELHUM_", "%"), ("FSNT", "W/m²"),
                   ("RHREFHT", "%"), ("TMQ", "kg/m²"), ("U10", "m/s")):
        if ch.startswith(pre):
            return u
    return ""


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=7.5)


def change_panel(ax, items, xlabel):
    """items: list of (ylabel, median %, note, unstable). Bars clipped at ±CLIP; counts in a column on the right."""
    n = len(items)
    y = np.arange(n)[::-1]
    for yi, (lab, med, note, unst) in zip(y, items):
        if med is None:
            ax.scatter([0], [yi], marker="D", s=36, color=INK, zorder=3)
            note = "reference"
        else:
            v = float(np.clip(med, -CLIP, CLIP))
            ax.barh(yi, v, height=0.55, color=BLUE if med < 0 else RED)
            if abs(med) > CLIP:
                ax.text(v + (0.5 if med < 0 else -0.5), yi, "%+.0f%% (off scale)" % med, va="center",
                        ha="left" if med < 0 else "right", fontsize=7, color="white", fontweight="bold")
            else:
                ax.text(v + (-0.4 if med < 0 else 0.4), yi, "%+.1f%%" % med, va="center",
                        ha="right" if med < 0 else "left", fontsize=7, color=INK2)
        if unst:
            note += "  |  UNSTABLE: %d of 8 rollouts left the bounds" % unst
        ax.text(CLIP * 1.08, yi, note, va="center", ha="left", fontsize=7.5, color=INK2, clip_on=False)
    ax.axvline(0, color=INK2, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=7.5)
    ax.set_xlim(-CLIP, CLIP)
    ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    style(ax)


def fig_section(sec, names, data, path):
    """<id>_comparison.png: paired change vs the compared model. <id>_series.png (optional): 30-yr time series."""
    yrs = np.asarray(la.YEARS)
    sel = (yrs >= SPAN[0]) & (yrs <= SPAN[1])
    sc = lc.scale(names)
    title = {x["code"]: x["label"] for x in EXPS}
    res = []
    for a, b in sec["pairs"]:
        Ea, Eb = data[a][1], data[b][1]
        pr = [lc.paired(Ea[:, :, i], Eb[:, :, i], sel) for i in range(len(names))]
        m = np.array([t["mean"] for t in pr]) * 100
        cls = [t["cls"] for t in pr]
        res.append(dict(a=a, b=b, median=float(np.median(m)), better=cls.count("LOWER"), worse=cls.count("HIGHER"),
                        same=len(cls) - cls.count("LOWER") - cls.count("HIGHER"), pair=dict(zip(names, pr)),
                        unstable=int(sum(data[a][3]))))
    items = [("%s\ncompared with: %s" % (title[r["a"]], title[r["b"]]), r["median"],
              "%d better, %d worse, %d no clear change" % (r["better"], r["worse"], r["same"]), r["unstable"])
             for r in res]
    fig, ax = plt.subplots(figsize=(16, 0.62 * len(res) + 1.3))
    change_panel(ax, items, "median change in 30-year error across the 99 channels, final decade 2065-74 (%)   |   "
                            "left of 0 = the first model is better")
    fig.subplots_adjust(left=0.42, right=0.72, top=0.97, bottom=max(0.08, 0.9 / (0.62 * len(res) + 1.3)))
    fig.savefig(str(path).replace(".png", "_comparison.png"), dpi=150)
    plt.close(fig)
    series = sec.get("series")
    if series:
        fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
        for ax, ch in zip(axs, sec["fields"]):
            i = names.index(ch)
            for k, arm in enumerate(series):
                e = data[arm][1][:, :, i] * sc[i]
                ax.fill_between(yrs, np.nanmin(e, axis=0), np.nanmax(e, axis=0), color=CAT[k], alpha=0.12, linewidth=0)
                ax.plot(yrs, np.nanmedian(e, axis=0), color=CAT[k], linewidth=1.6, label=title[arm])
            ax.axvspan(SPAN[0], SPAN[1] + 1, color="#f1f0ec", zorder=0)
            ax.set_title(FIELD_NAME.get(ch, ch), fontsize=9, color=INK, loc="left")
            ax.set_ylabel(unit(ch), fontsize=8, color=INK2)
            style(ax)
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=1, frameon=False, fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.07 * len(series)))
        fig.savefig(str(path).replace(".png", "_series.png"), dpi=150)
        plt.close(fig)
    return res


def write_section_table(sec, res, path):
    title = {x["code"]: x["label"] for x in EXPS}
    keys = ["PS", "TREFHT", "PRECT", "Z3_l12", "U_l04"]
    md = ["| model | compared with | median change | channels better / worse / no clear change | stable rollouts | "
          + " | ".join(FIELD_NAME[k] for k in keys) + " |", "|---|---|---|---|---|" + "---|" * len(keys)]
    for r in res:
        cells = ["%+.0f%%%s" % (100 * r["pair"][k]["mean"], "" if r["pair"][k]["cls"] in ("LOWER", "HIGHER") else " ~")
                 for k in keys]
        md.append("| %s | %s | %+.1f%% | %d / %d / %d | %d of 8 | %s |" % (
            title[r["a"]], title[r["b"]], r["median"], r["better"], r["worse"], r["same"], 8 - r["unstable"],
            " | ".join(cells)))
    open(path, "w").write("\n".join(md) + "\n")
    json.dump([{k: v for k, v in r.items() if k != "pair"} | {"key": {k: r["pair"][k] for k in keys + (
        sec.get("fields") or [])}} for r in res], open(str(path).replace(".md", ".json"), "w"), indent=1)


def write_tables(rows, names, tdir):
    rows = ordered(rows)
    head = ["experiment", "family", "start dates", "dry-air mass", "Z3 levels", "loss weights", "inputs", "training",
            "code name", "reference", "unstable rollouts (of 8)", "median change %", "channels better",
            "channels worse", "no clear change"] + ["%s change %%" % n for _, n in KEY]
    out = []
    for r in rows:
        s = summary(r)
        row = [r["label"], r["family"], r["dates"], r["dry"], r["z3"], r["weights"], r["inputs"], r["training"],
               r["code"], r["ref"], r["n_unstable"]]
        if s is None:
            row += ["reference", "", "", ""] + ["" for _ in KEY]
        else:
            row += ["%+.2f" % s["median"], s["better"], s["worse"], s["same"]]
            row += ["%+.1f%s" % (100 * r["pair"][c]["mean"], "" if r["pair"][c]["cls"] in ("LOWER", "HIGHER") else
                                 " (no clear change)") for c, _ in KEY]
        out.append(row)
    with open(tdir / "all_experiments.csv", "w", newline="") as f:
        csv.writer(f).writerows([head] + out)

    md = ["# Every 30-year experiment, side by side", "",
          "Each row is one model rolled out 8 times for 30 years. \"Change\" is the change in 30-year error against the "
          "reference model on the same start dates (negative = better), final decade 2065-74. The reference is the "
          "best model before the December retrains: dry-air mass kept fixed in training, Z3 l15-l17 recomputed from "
          "temperature during rollouts, epoch 40.", "",
          "| experiment | start dates | stable rollouts | median change | better / worse / no clear change | "
          "surface pressure | 2-m temperature | precipitation | height l12 | wind l04 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = summary(r)
        st = "%d of 8" % (8 - r["n_unstable"])
        if s is None:
            md.append("| **%s** | %s | %s | reference | | | | | | |" % (r["label"], r["dates"], st))
            continue
        cell = lambda c: "%+.0f%%%s" % (100 * r["pair"][c]["mean"], "" if r["pair"][c]["cls"] in ("LOWER", "HIGHER")
                                       else " ~")
        md.append("| %s | %s | %s | %+.1f%% | %d / %d / %d | %s | %s | %s | %s | %s |"
                  % (r["label"], r["dates"], st, s["median"], s["better"], s["worse"], s["same"], cell("PS"),
                     cell("TREFHT"), cell("PRECT"), cell("Z3_l12"), cell("U_l04")))
    md += ["", "`~` = no clear change (95% CI includes 0). Full per-experiment settings and 12 key fields: "
           "`all_experiments.csv`."]
    open(tdir / "all_experiments.md", "w").write("\n".join(md) + "\n")

    cat = ["# What each experiment changed", "",
           "| experiment | dry-air mass | Z3 (geopotential height) levels | loss weights | inputs the network reads | "
           "training / checkpoint | code name |", "|---|---|---|---|---|---|---|"]
    seen = set()
    for r in rows:
        key = (r["label"], r["code"])
        if key in seen:
            continue
        seen.add(key)
        cat.append("| %s | %s | %s | %s | %s | %s | `%s` |" % (r["label"], r["dry"], r["z3"], r["weights"],
                                                              r["inputs"], r["training"], r["code"]))
    open(tdir / "catalogue.md", "w").write("\n".join(cat) + "\n")

    sc_rows = [["experiment", "start dates"] + [n for _, n in KEY]]
    for r in rows:
        sc_rows.append([r["label"], r["dates"]] + ["%.4g" % r["level"][c] for c, _ in KEY])
    with open(tdir / "final_decade_error_levels.csv", "w", newline="") as f:
        csv.writer(f).writerows(sc_rows)
    json.dump([{k: v for k, v in r.items() if k != "level"} | {"summary": summary(r)} for r in rows],
              open(tdir / "all_experiments.json", "w"), indent=1, default=str)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = Path(a.out_dir)
    for d in ("cache", "figures", "tables"):
        (out / d).mkdir(parents=True, exist_ok=True)
    names, C, w = climate()
    for c, _ in KEY:
        assert c in names, c
    codes = [x["code"] for x in EXPS]
    assert len(set(codes)) == len(codes)
    jobs = [(c, str(out / "cache"), C, w, names) for c in codes]
    data = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for code, mem, E, rep, unstable in ex.map(load_one, jobs):
            data[code] = (mem, E, rep, unstable)
            print("loaded %-32s A0 repro %.1e unstable %d/8" % (code, rep, sum(unstable)), flush=True)
    bad = {c: v[2] for c, v in data.items() if not v[2] <= lc.REPRO_TOL}
    if bad:
        print("ERROR ALL_EXPERIMENTS_A0 %s" % bad)
        return 1
    rows = analyse(names, data)
    by_code = {r["code"]: r for r in rows}
    fig_overview(rows, out / "figures" / "overview_median_change.png")
    fig_heatmap(rows, out / "figures" / "key_fields_heatmap.png")
    write_tables(rows, names, out / "tables")
    md = ["| experiment | best checkpoint | checkpoints considered | median change vs previous best | better / worse |",
          "|---|---|---|---|---|"]
    for r, lab, codes in best_rows(rows):
        sm = summary(r)
        md.append("| %s | %s | %s | %s | %s |" % (lab.split(" — ")[0], CKPT[r["code"]] + (
            " (alternative dates)" if r["dates"] != "standard" else ""), ", ".join(
            CKPT[c] + (" alt." if by_code[c]["dates"] != "standard" else "") for c in codes),
            "reference" if sm is None else "%+.1f%%" % sm["median"],
            "" if sm is None else "%d / %d" % (sm["better"], sm["worse"])))
    open(out / "tables" / "overview_best.md", "w").write("\n".join(md) + "\n")
    for sec in SECTIONS:
        res = fig_section(sec, names, data, out / "figures" / ("%s.png" % sec["id"]))
        write_section_table(sec, res, out / "tables" / ("%s.md" % sec["id"]))
        print("SECTION %s: %s" % (sec["id"], "; ".join("%s vs %s %+.2f%% (%d/%d) unstable %d" % (
            r["a"], r["b"], r["median"], r["better"], r["worse"], r["unstable"]) for r in res)), flush=True)
    for r in ordered(rows):
        s = summary(r)
        print("%-34s %-11s %s" % (r["code"], r["dates"], "reference" if s is None else
                                   "median %+6.2f%%  better %2d worse %2d  unstable %d" % (
                                       s["median"], s["better"], s["worse"], r["n_unstable"])))
    print("ALL_EXPERIMENTS_OK n=%d out=%s" % (len(rows), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
