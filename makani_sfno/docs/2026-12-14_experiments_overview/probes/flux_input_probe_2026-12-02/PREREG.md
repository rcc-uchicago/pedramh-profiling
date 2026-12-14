# Flux input-use probe (prereg, 2026-12-02, before any number)

The user: "yes do that". This is step 2 of the "borrow ACE2's output-only fluxes" plan.
- **Step 1** is the ACE2-like test, running in `../ace2like_weights_2026-12-02/`.
- **Step 3** is a retrain with the fluxes output-only. It needs a loader change (`n_diagnostic_channels` is pinned to
  1) and a from-scratch run. It is the user's call.

## Question

How much does the model read each fed-back non-core channel **as an input**? A channel it barely reads can be made
output-only cheaply. A channel it leans on is either real information (FSNT as the only cloud signal in the state) or
a drift path, and only a retrain can tell those apart.

## Method (`flux_input_probe.py`, `FLUX_PROBE_SELFTEST_OK`)

- **Model:** D-eq e40's EMA (G4D v39, `../floored_weights_2026-12-01/ema_D-eq-e40.tar`). That is the incumbent's
  weights, with the long rolls' inference settings: Z3 hook on l15–17 and the dry-air fix from the config. Code is
  t1-z3hypso a2ce6852c2ba.
- **Initial conditions:** 16, at 2044 frames 8 + 90k (every 22.5 days through the year).
- **Nudge:** for each probed input channel c, replace its input field with its own value 6 h earlier (frame IC−1,
  same pipeline). Roll 20 steps with `stream_rollout`'s step body; every roll re-caches the same forcing.
- **Response:** at leads 1, 4 and 20 (6 h, 24 h, 5 d), the area-weighted RMS difference from the unperturbed roll.
  It is taken over the CORE outputs (PS and the 3-D T/U/V/RELHUM), excluding c itself. Each output is in units of its
  6-h tendency std δ, divided by the nudge's own size in δ units.
- **Use ratio:** U_c = that response ÷ the median response over 10 core reference channels (PS, T_l05/l10/l15,
  U_l05/l10, V_l10, RELHUM_l05/l10/l15), each nudged the same way.
- **Probed (candidates):**
  - the fluxes FSNT and FSNTOA;
  - the derived and near-surface channels TMQ, PSL, TREFHT, U10 and RHREFHT;
  - Z3_l05, Z3_l12, and the Z3 column l00–14 nudged together.
- **Context only:** the ALL row (every input nudged at once).
- **Determinism:** the base roll is repeated, and the max |difference| is reported.

## Rules (fixed now)

- **Per candidate:** USED if U_c ≥ 0.10 at 6 h, else UNUSED.
- **Verdict:**
  - `FLUX_PROBE=FLUXES_USED` if FSNT **and** FSNTOA are USED.
  - `FLUXES_UNUSED` if neither is.
  - `FLUXES_MIXED` otherwise.
- **What each verdict means:**
  - **FLUXES_UNUSED:** making the fluxes output-only removes an input the model doesn't rely on. It is a low-risk
    retrain arm; the expected change to the dynamics is small, and any long-roll gain would come from cutting a weak
    feedback path.
  - **FLUXES_USED:** the model leans on the fluxes. Making them output-only could cost radiation or cloud skill. The
    retrain is then the only discriminator, and it is higher risk.
  - **MIXED:** report it; no claim.
- The 24 h and 5 d ratios and the derived channels are reported descriptively: is feedback through a channel growing
  faster than through the core?
- **VOID** if FLUX_PROBE_OK is missing, or the determinism difference exceeds 1e-3 in z-space (then a USED/UNUSED
  call at the 0.10 level isn't trustworthy).

## Predictions (main session, before data)

- **FSNT is USED: 0.65.** It carries cloud and surface information found nowhere else in the state.
- **FSNTOA is USED: 0.55.**
- **Verdict:** FLUXES_USED 0.45, FLUXES_MIXED 0.25, FLUXES_UNUSED 0.30.
- **TMQ is USED: 0.5.** It is redundant with RELHUM + T, so the model could ignore it or lean on it.
- **PSL is UNUSED: 0.6.**
- **The Z3 column is USED: 0.8.**

## Not established

- One model, one year, 16 ICs.
- A stale-by-6-h nudge measures local sensitivity, not whether the information is *needed*: a channel could be read
  but be replaceable.
- Input use is not harm. A USED flux could be information or a drift path, and only the output-only retrain separates
  them.

## Cost

One debug node, under 45 min.

## Addendum A1 (2026-12-02, after run 7909654, before the rerun)

**Run 7909654 is VOID (my bug).** It ended FLUX_PROBE_OK, but σ came from the run's `global_stds.npy[:99]`. That
file holds all 101 pack channels, including SOILWATER/TSOI at positions 8–9. So every channel from T_l00 on was scaled
with the σ of the channel two places later. FSNT and FSNTOA (positions 6–7) were right; the core responses and the
reference medians were not, so every U_c it printed is meaningless. Its output is kept as
`results_VOID_7909654.json`, not read.

**Fixes:**
- σ is mapped through the run's `out_channels`, checked to equal the pack's index of the run's names, and checked to
  equal the pack's `global_stds`. The check passes offline: PS σ/δ = 38.6, as in every earlier study.
- The `ALL` row no longer excludes its own channels (it was NaN by construction).
- The per-IC responses are saved, so a later scaling error can be recomputed without a rerun.

**Rules, thresholds and predictions are unchanged.**

A note on interpretation, recorded now: FSNT/FSNTOA have σ/δ = 0.73. Their 6-h change exceeds their full-field
spread, because the diurnal cycle moves the sunlit half by 90° in 6 h. A stale-by-6-h flux is therefore an
**inconsistent** field relative to that step's insolation forcing, not just a slightly old one. U_c for the fluxes
then measures how strongly the model reacts to a flux that disagrees with the sun, which bounds input use from above.
