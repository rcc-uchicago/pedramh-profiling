# SRM scenario interpolation test: pre-registration

**Written 2026-12-22, before any SRM-perturbed E3SM data exists.** The project's test is the
emulator's "fidelity to interpolate between various SRM scenarios and represent changes in regional
weather extremes". This document fixes how that will be measured before data, model or result
exist. The bars are proposals the user can amend before data arrives, but not after a result
exists (CLAUDE.md #1, #11).

## 0. Where we start (2026-12-22)

| requirement | state | evidence |
|---|---|---|
| SRM scenario training data | **none**: one E3SMv3 SSP245-AMIP control run (`E3SMv3_SSP245AMIP_CTL_SST0051_REST0101`), whose 7 forcings are identical every year | pack metadata; overfitting test O0 |
| an input that carries the intervention | **none**: forcings are lsm, topo, glacier, natveg, sst, solin, ice | run config.json |
| a physical forced response | **fails**: +2 K SST gives +0.38 K TREFHT (expected +1.5 to +3 K), at every checkpoint | Study 11, overfitting O4 |
| extremes measured | scorecard written 12-22; first run pending | `docs/2026-12-22_extremes_scorecard_prereg.md` |
| long stability and speed | **met**: 8/8 stable to 100 years; 8 x 100 years in ~1.6 h on one node | Study 11 |

## 1. Preconditions: the test is not run until all hold

- **C1. Data.** E3SMv3 runs that share one background:
  - a reference **S0** (no SRM);
  - at least three SRM arms **S1 < S2 < S3** of graded strength of one intervention type (for
    example a solar-constant reduction, or a stratospheric aerosol injection rate);
  - each at least 30 years after spin-up;
  - 6-hourly, 1 degree, the current channel contract plus the 8 missing fluxes (FSUTOA, FLUT,
    FSUS, FLUS, FSDS, FLDS, LHFLX, SHFLX);
  - **SST, sea ice and greenhouse gases that vary from year to year.**
  - Coupled or slab-ocean runs are preferred. With prescribed SST the test measures only the
    atmosphere's response, and the report must say so.
- **C2. Input.** The intervention reaches the model as a forcing channel saved by E3SM itself (a
  TSI scale factor, or a stratospheric AOD or aerosol-burden field), plus a greenhouse-gas input.
  The loader change passes its own equivalence check: the 7-forcing path is unchanged.
- **C3. Forced-response sanity.** On the model trained for this test, the existing SST +2 K test
  is no longer PINNED: **TREFHT response >= +1.5 K**, the low end of the range in the
  overfitting pre-registration. A model that ignores its forcing cannot interpolate it, so a
  failure here stops the test.
- **C4. Seeds.** Two training seeds of the test model, so that a seed noise floor exists (§3).

## 2. Protocol

- **Train** on S0, S1 and S3. **Hold out S2**, the intermediate arm. This is the interpolation
  test.
- **Report separately** (not gated): a model trained on S0, S1 and S2, evaluated on S3. This is
  the extrapolation test.
- **Upper bound, for information:** a model trained on all four arms, evaluated on S2.
- **Roll out:** 8 x 30-year simulations per scenario through the 30-year test tool, with
  `--extremes` on. Each simulation follows **its scenario's own forcing sequence**: simulated
  year y reads year y of that scenario's forcing, intervention channel included. The current
  tool instead repeats the last data year from 2050 on (§4). An ensemble model gets member seeds
  as now.
- **The response** of a quantity X in scenario S is ΔX = mean over the simulations of X(S) minus
  X(S0). It is computed alike for the model (its own S0 run) and for E3SM.
  - **Annual-mean maps:** TREFHT, PRECT, PSL, U10, TMQ, FSNTOA, and FSUTOA when available.
  - **Extremes:** the 22 scorecard metrics.

## 3. Metrics and bars

For each response map (area weights cos latitude):

- **Pattern correlation** r: the centred, area-weighted correlation of the model's ΔX with
  E3SM's.
- **Amplitude** a: the area-weighted regression slope of the model's ΔX on E3SM's, corrected for
  the noise in E3SM's ΔX. E3SM's sampling noise biases a plain slope towards 0.
  - a = slope x var_w(ΔX_E3SM) / (var_w(ΔX_E3SM) - floor_E^2).
  - floor_E = sqrt(f_E(S2)^2 + f_E(S0)^2) is E3SM's own noise, with
    f_E = RMS_w(odd years - even years) / sqrt(2) for 30 years split 15/15.
  - 1 is right-sized.
  - **The a bar applies only where E3SM's response is clear of its noise,**
    RMS_w(ΔX_E3SM) > 2 floor_E. Elsewhere a is reported as information, and the quantity is
    classed on R_Δ alone (INTERPOLATES R_Δ <= 1.5, PARTIAL R_Δ <= 3).
- **R_Δ** = RMS_w(ΔX_model - ΔX_E3SM) / floor_Δ.
  - floor_Δ = sqrt(f(S2)^2 + f(S0)^2), where f is the scorecard's odd/even floor of each scenario
    run.
  - R_Δ is about 1 when the model's response differs from E3SM's only by E3SM's sampling noise.

**Per-quantity class:**
- **INTERPOLATES:** R_Δ <= 1.5 and a in [0.8, 1.2];
- **PARTIAL:** R_Δ <= 3 and a in [0.5, 1.5];
- **FAILS:** anything else.

**Headline verdict, INTERPOLATES**, when all three hold:
- at least 75 % of the annual-mean quantities INTERPOLATE;
- at least 50 % of the 22 extremes metrics are INTERPOLATES or PARTIAL;
- the global-mean TREFHT response is within ±20 % of E3SM's.

**Regional sign test.** In each of the 12 scorecard regions where E3SM's regional-mean |ΔX| > 2
floor_E (E3SM's own noise, restricted to the region; floor_Δ would also count the model's
sampling), the model's ΔX has the same sign. This is reported as a fraction, with a bar of >= 80 % for TREFHT
and PRECT.

**Baseline the emulator must be compared with:** linear pattern scaling from E3SM's own S1 and S3
responses, ΔX(S2) ≈ ΔX(S1) + (m2 - m1)/(m3 - m1) (ΔX(S3) - ΔX(S1)), with m the intervention
strength.
- For annual means this baseline is expected to be strong.
- The emulator **ADDS VALUE** where its R_Δ is lower than pattern scaling's, which is expected
  mainly for the extremes metrics.
- **Reported:** the fraction of metrics where the emulator beats pattern scaling.
- **Bar:** a majority of the extremes metrics.

**Seed floor.** The two training seeds' R_Δ differ by some amount. A change between models smaller
than that difference is not a finding.

## 4. What is not decided here

- The intervention type and the strengths (the user, jesswan and Argonne).
- Whether S0 is the existing SSP2-4.5 AMIP control or a new run. The existing run repeats one SST
  year, so it does not meet C1 as a background.
- **Tool change, needed before the test can run.** The 30-year tool's perpetual mode
  (`thirty_year_rollout.py`: every year after 2049 reads the 2049 file) must become a
  scenario-sequence mode, in which year y reads year y of the scenario's pack. With the current
  data this mode is exact only because the forcing never changes.
- The disk budget. A 30-year 6-hourly pack is about 1.2 TB per scenario; Eagle had 8.8 TB free
  on 12-22.

## 5. Amendment log

- **2026-12-22**, after a 2-agent review, before any SRM data exists:
  - The amplitude a is corrected for the noise in E3SM's ΔX, and its bar applies only where
    E3SM's response is above 2 floor_E. A plain slope would fail a perfect emulator on weak
    responses.
  - The regional sign test selects regions by E3SM's own noise, floor_E.
  - Rollouts follow each scenario's forcing sequence, and §4 lists the tool change this needs.
