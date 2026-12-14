# Is per-channel loss weighting worth it for our 99-channel makani model? (2026-12-01)

The user: "use 2 subagents to determine if channel weighting is worth it with the number of channels we have, as ace2
also does it, use fresh context make sure there is no hypothesis collapse or circular checks."

- **Workflow:** `wf_16f572ce-370`. Raw outputs are in `agents_raw.json`.
- **The two agents:** a MECHANISM lens (code and normalisation statistics) and an EVIDENCE lens (our measured runs
  and the published papers). They ran in parallel with a facts-only brief: no main-session lean, and earlier documents
  flagged as claims, not evidence. Each had to give all outcome classes a probability, steelman its lowest, and tag
  every claim.
- **Models:** both on Opus 5.5. The evidence agent was meant to run on Fable 5.1, but Fable needed usage credits this
  account doesn't have, so it was re-run on Opus. Model diversity was lost, so the agreement below may partly be shared
  priors.
- **Checking:** the main session re-derived the citations directly from the primary files (§3), not through another
  agent.

## 1. Verdicts

| class | mechanism | evidence | adjudicated |
|---|---|---|---|
| W1 not worth it: constant weights are adequate | 0.27 | **0.42** | **0.35** |
| W2 only as a narrow, targeted change | 0.20 | 0.18 | 0.19 |
| W3 a systematic tendency/variance scheme with stabilisers | 0.10 | 0.08 | 0.09 |
| W4 ACE2-style hand-set weights | 0.03 | 0.05 | 0.04 |
| W5 only a new experiment decides | **0.40** | 0.27 | 0.33 |

- **Agreement:**
  - Both rank W1 and W5 on top (0.67–0.69 combined) and W4 last.
  - Both name the same cheapest discriminating fact: BP16 has never been rolled 30 yr with the Z3 hook on.
- **Disagreement:**
  - Mechanism leans W5: weighting clearly works short-range, so a non-starving scheme is untested.
  - Evidence leans W1: the long-horizon record is negative, and the remaining error has no concentrated target.
- **Their stage-1 designs differ, so they did not converge on one plan:**
  - Mechanism: a narrow PS/T boost from scratch to e16 (~26 node-h).
  - Evidence: a tempered (σ/δ)¹ clipped to [1, 30] with Z3_l13–17 at 0, fine-tuned from v39 at constant LR, two
    replicates (~45 node-h).

## 2. What the evidence says (main-session checked, §3)

1. **Constant weights give a very uneven loss on 99 channels:**
   - The loss shares are RELHUM 37.7%, U+V 42.1%, PRECT 10.8%, T 3.9%, all Z3 0.19% and PS 0.0095%.
   - Each 18-level block gets 18% of the weight but between 0.2% and 38% of the loss.
   - Two reasons: z-scoring by the full-field σ includes static topography in PS and in the terrain-following Z3, and
     the loss is on the state, not the tendency.
2. **Even so, slow channels are learned.** Per step, PS error is ~0.6 of its 6-h change (INFERRED, mechanism). Only
   near-static Z3_l15–17 are poor, and EZ diagnoses them already.
3. **B′, our one weighting test, is a trade, not a gain, and it failed long-horizon:**
   - *Short range:* PS 6-h RMSE ×0.378, Z3 ×0.511 and the median channel ×0.935, with 60/99 channels better. But the
     tropospheric U/V/T/RELHUM l05–17 got worse (median ×1.057), FSNT ×1.22 and U10 ×1.11.
   - *Where that comes from:* renormalising the weights starved PRECT, FSNT, RELHUM and U10 by 37–200× against
     constant.
   - *Training:* 3/3 deaths at the e24 restart.
   - *30 yr:* BP16 has 11 channels past 3σ in all 8 members; TMQ drifts +16.5 kg/m²/decade, TREFHT +1.85 K and PS
     +1.62 hPa. Degradation starts in year 1 (median 1.13, TMQ 1.47) and PS is never better than G4D16 after 2045.
4. **ACE2's weights don't transfer:**
   - Inside ACE2 the residual (tendency) normalisation does the work; the hand weights are second order.
   - Mapped onto our channels, tendency normalisation hands Z3_l17 99.6% of the loss, because ACE2 carries no
     terrain-following Z3.
   - No same-data ACE2-vs-makani comparison exists, and the literature has no ablation of ACE2/GraphCast/FCN3 weights.
     ACE v1 has one single-run residual-vs-full-field ablation (EVIDENCE, paper read by the agent; not re-checked here).
5. **Little long-roll headroom is left after the hook:**
   - T1Z40's PS last-window RMSE is 0.83 hPa, against 12–16 unhooked.
   - Its median channel is 1.06× the floor.
   - Its X_fn_noU is 11.6–13.0, against a null of 3–10, spread thinly over channels: the largest is TREFHT at 0.54.

## 3. Main-session check of the cited numbers (primary files, this session)

| claim | agent | recomputed | status |
|---|---|---|---|
| σ/δ PS 38.60, Z3_l17 9043 | M | 38.60, 9043.48 | ✓ |
| E1 loss shares (PS 0.0095%, RELHUM 37.7%, UV 42.1%, T 3.9%) | M, E | same (`z3_information_2026-11-05/out_7824590/e1/results.json`) | ✓ |
| B′/G4D e15 6 h: PS 0.378, Z3 gm 0.511, median 0.935, 60/99, FSNT 1.221 | M, E | identical (`m_scores.json`) | ✓ |
| tropospheric l05–17 ratio 1.053 | E | median 1.057 (mean 1.039) | ✓ (≈) |
| BP16 drift PS 1.62, TREFHT 1.85, TMQ 16.54; S1_16 ≈ 0 | M, E | identical | ✓ |
| BP16 2045 median 1.13, TMQ 1.47, PS 0.97; 2046 2.02 / 3.49 / 1.33 | E | identical | ✓ |
| T1Z40 PS FD 1.21 hPa; last-window PS 0.83 / 0.86 | M, E | 1.21; 0.83 / 0.86 | ✓ |
| ACE2 weights enter as w² (`fme/core/loss.py:317-318`) | M | `self.loss(self.weights * x, self.weights * y)` | ✓ |
| "constant-weight checkpoints never collapsed; all ~18 pass" | E | **32 arms have survival data; 2 fail RS: BP16 (8/8 members) and T1D23 (2/8), a constant-weight hooked arm** | ✗ overstated: none collapsed, but T1D23 fails the 3σ requirement, so the rule-of-three bound is not 0/18 |

The one correction does not change either agent's ranking.

## 4. Answer

**Not worth a from-scratch retrain now.** With 99 mostly vertical channels, constant weighting is very uneven. But
the error it leaves is already handled by the hook (PS, near-surface Z3), or small and spread out. The one systematic
scheme bought short-range PS/Z3 skill by starving the moist and radiative channels, then destabilised in training and
at 30 yr. ACE2's scheme cannot be copied literally.

**The one cheap open question decides between W1 and W5:** does B′'s checkpoint survive 30 yr with the Z3 hook on?
- If **hooked BP16 still collapses**, the failure is the moisture-starvation route, not the Z3 mode. That points to
  W1: stop weighting work.
- If **it survives and beats the hooked constant arm** (T1D15) on X_fn_noU by more than 0.140, then a non-starving
  scheme (tempered, or narrow PS/T) is worth a ~26–45 node-h test before any 2-seed claim.

**Cost:**
- Stage 0 is ~2 node-h of inference.
- It runs from the t1-z3hypso hook machinery, frozen until check A 7903804 ends.
- It needs a prereg addendum with the decision rule written first. Both agents' rules agree in substance: RS failure
  → W1; RS pass but ln X_fn_noU > −0.140 → W1; otherwise W5.

## 5. Open (from the agents, not resolved here)

- Whether the m_scores validation metrics are EMA, and on which window.
- FourCastNet 3's exact w_c formula; any GraphCast weight retrain.
- Every weighted variant of our recipe would cross a CosineAnnealingWarmRestarts restart (EZ uses T_0 = 20 too); a
  no-restart schedule has never been tried with weighting.

## 6. Addendum (same day): the user, "since we are removing Z3_l15-17, shouldn't that change perspective?"

B′'s capped (σ/δ)² weights recomputed on the 99 channels, from the pack stats (main session):

| scheme | weight shares | weight vs constant |
|---|---|---|
| B′ as run (all in loss) | Z3_l00-12 39.7%, Z3_l15-17 22.9%, Z3_l13-14 15.2%, T 9.1%, PS 7.6% | PRECT 1/185, FSNT 1/197, U10 1/37, RELHUM_l10 1/57 |
| EZ-style (Z3_l15-17 = 0) | Z3_l00-12 **51.4%**, Z3_l13-14 19.8%, T 11.8%, PS 9.9% | PRECT 1/147, FSNT 1/157, U10 1/29, RELHUM_l10 1/45 |
| B″ (Z3_l13-17 = 0) | Z3_l00-12 **64.1%**, T 14.7%, PS 12.3% | PRECT 1/121, FSNT 1/129, U10 1/24, RELHUM_l10 1/37 |

**What changes:**
1. **The training-instability evidence is weaker for any EZ-based scheme.** The near-static terms that the
   (descriptive) HZ probe pointed at are out of the loss. B′'s e24 deaths no longer clearly predict what a weighted EZ
   would do.
2. **Stage 0 becomes asymmetric.** BP16 was trained with Z3_l15-17 at the cap, holding 23% of the weight.
   - A *pass* is still informative: the collapse ran through the near-surface Z3 mode that EZ removes.
   - A *fail* no longer says "stop all weighting". It says only that the (σ/δ)² family fails.
   - Corrected rule: hooked BP16 RS fail → drop the (σ/δ)² family, and narrow schemes stay open.
3. **The baseline is EZ, not G4D.** EZ is the constant-weight arm with Z3_l15-17 out. Any weighting test should be
   "EZ + weights", matched to EZ, and read after EZ.

**What does not change:**
- The (σ/δ)² family still starves the moist and radiative channels 29–157×, even with Z3_l15-17 removed. The whole Z3
  column is slow (σ/δ 16–28), so the weight just moves to Z3_l00-12, and starving those channels is the prime suspect
  for BP16's TMQ runaway.
- ACE2's scheme still doesn't transfer, for the same reason.
- The long-roll headroom is the same.

**Revised estimate:**
- W1 0.35 → 0.30
- W2 0.19 → **0.25**: a narrow boost that doesn't starve any channel, on EZ
- W3 0.09 → 0.08
- W4 0.04
- W5 0.33

**The candidate if anything runs:**
- EZ's frozen recipe plus a narrow, bounded PS (and T) up-weight, with every other channel at constant. That is the
  mechanism agent's design, moved onto EZ.
- Run it after EZ's R1–R4, as a matched arm of ~28–37 node-h.
- Stage 0 (~2 node-h) is optional context, not a gate.

## 7. Stage 0 result (debug 7905624, 12-01): `BP16H=BH_STABLE_NOGAIN`

- **Hooked BP16 survives 30 yr with no drift.** The unhooked collapse ran through the near-surface Z3 mode, not
  through moisture starvation. Both agents' leading hypothesis, and mine, were wrong.
- **It beats the hooked constant arm T1D15** on X_fn_noU (ln −0.300), PS (1.03 vs 1.40 hPa) and 4 of 5 classes.
- **It loses on radiation:** FSNT/FSNTOA r 1.94 vs 1.24, class ln +0.895. Those are the channels B′ starved most
  (1/197 of constant).
- **Revised view (main session):** systematic weighting does pay on long rolls when the Z3 mode is handled. What
  remains is to find a scheme that keeps the gain without starving radiation.
