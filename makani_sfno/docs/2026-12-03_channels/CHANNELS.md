# Model channels: forcing, prognostic and diagnostic (2026-12-03)

This is every channel in the production pack (`data/e3sm_makani_alldata_production`) and its role.
- **Current:** the current best model, **D-eq-hookinf-e40** (run `f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4`, EMA
  checkpoint v39).
- **Next:** the planned retrain, **E-eq-hooktrain-e40** (EZ).

The table is generated from the run's `config.json` and the pack's `metadata/data.json`, and its counts are checked.

**Data:**
- **Simulation:** E3SMv3 (atmosphere model EAMv3), the SSP2-4.5 AMIP run.
- **Grid and step:** 1° (180 × 360), 6-h step.
- **Years:** train 2015–2044, validation 2045–2047, test 2048–2049.

## Roles

| Role | Meaning | Count | Channels |
|---|---|---|---|
| **Prognostic** | Predicted, and fed back as next step's input | **98** | PS, TREFHT, U10, RHREFHT, PSL, TMQ, FSNT, FSNTOA + T, U, V, Z3, RELHUM × 18 levels |
| **Diagnostic** | Predicted only, never fed back | **1** | PRECT |
| **Forcing** | Prescribed input, never predicted | **7** | lsm, topo, glacier, natveg, sst, solin, ice |
| Dropped | In the pack, not used | 2 | SOILWATER_10CM, TSOI_10CM |

**Network size:** 105 inputs (98 prognostic + 7 forcing) and 99 outputs (98 prognostic + PRECT).

## Every channel

\* **Levels are terrain-following (sigma-like), not pressure levels.** The hPa value is a nominal label only;
Z3_l17 correlates 0.979 with topography over land.

**Loss weights:**
- **Current (D-eq):** equal, 1/99 per output channel.
- **Next (EZ):** 1/99, except 0 on Z3_l15–17.
- The **Next** column shows what changes in EZ.

**Not checked:** the descriptions and units are the standard EAM ones, not read from the files.

| # | Channel | Description | Units | Level | Role | Input | Output | Loss now | Loss next | Next run |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `PS` | Surface pressure | Pa | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 2 | `TREFHT` | 2 m temperature | K | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 3 | `U10` | 10 m wind speed | m/s | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 4 | `RHREFHT` | 2 m relative humidity | % | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 5 | `PSL` | Sea-level pressure | Pa | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 6 | `TMQ` | Total precipitable water | kg/m² | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 7 | `FSNT` | Net solar flux, model top | W/m² | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 8 | `FSNTOA` | Net solar flux, top of atmosphere | W/m² | — | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 9 | `T_l00` | Temperature | K | 5 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 10 | `T_l01` | Temperature | K | 10 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 11 | `T_l02` | Temperature | K | 20 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 12 | `T_l03` | Temperature | K | 30 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 13 | `T_l04` | Temperature | K | 50 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 14 | `T_l05` | Temperature | K | 70 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 15 | `T_l06` | Temperature | K | 100 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 16 | `T_l07` | Temperature | K | 150 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 17 | `T_l08` | Temperature | K | 200 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 18 | `T_l09` | Temperature | K | 250 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 19 | `T_l10` | Temperature | K | 300 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 20 | `T_l11` | Temperature | K | 400 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 21 | `T_l12` | Temperature | K | 500 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 22 | `T_l13` | Temperature | K | 600 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 23 | `T_l14` | Temperature | K | 700 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 24 | `T_l15` | Temperature | K | 850 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 25 | `T_l16` | Temperature | K | 925 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 26 | `T_l17` | Temperature | K | 1000 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 27 | `U_l00` | Zonal wind | m/s | 5 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 28 | `U_l01` | Zonal wind | m/s | 10 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 29 | `U_l02` | Zonal wind | m/s | 20 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 30 | `U_l03` | Zonal wind | m/s | 30 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 31 | `U_l04` | Zonal wind | m/s | 50 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 32 | `U_l05` | Zonal wind | m/s | 70 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 33 | `U_l06` | Zonal wind | m/s | 100 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 34 | `U_l07` | Zonal wind | m/s | 150 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 35 | `U_l08` | Zonal wind | m/s | 200 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 36 | `U_l09` | Zonal wind | m/s | 250 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 37 | `U_l10` | Zonal wind | m/s | 300 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 38 | `U_l11` | Zonal wind | m/s | 400 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 39 | `U_l12` | Zonal wind | m/s | 500 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 40 | `U_l13` | Zonal wind | m/s | 600 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 41 | `U_l14` | Zonal wind | m/s | 700 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 42 | `U_l15` | Zonal wind | m/s | 850 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 43 | `U_l16` | Zonal wind | m/s | 925 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 44 | `U_l17` | Zonal wind | m/s | 1000 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 45 | `V_l00` | Meridional wind | m/s | 5 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 46 | `V_l01` | Meridional wind | m/s | 10 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 47 | `V_l02` | Meridional wind | m/s | 20 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 48 | `V_l03` | Meridional wind | m/s | 30 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 49 | `V_l04` | Meridional wind | m/s | 50 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 50 | `V_l05` | Meridional wind | m/s | 70 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 51 | `V_l06` | Meridional wind | m/s | 100 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 52 | `V_l07` | Meridional wind | m/s | 150 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 53 | `V_l08` | Meridional wind | m/s | 200 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 54 | `V_l09` | Meridional wind | m/s | 250 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 55 | `V_l10` | Meridional wind | m/s | 300 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 56 | `V_l11` | Meridional wind | m/s | 400 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 57 | `V_l12` | Meridional wind | m/s | 500 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 58 | `V_l13` | Meridional wind | m/s | 600 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 59 | `V_l14` | Meridional wind | m/s | 700 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 60 | `V_l15` | Meridional wind | m/s | 850 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 61 | `V_l16` | Meridional wind | m/s | 925 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 62 | `V_l17` | Meridional wind | m/s | 1000 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 63 | `Z3_l00` | Geopotential height | m | 5 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 64 | `Z3_l01` | Geopotential height | m | 10 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 65 | `Z3_l02` | Geopotential height | m | 20 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 66 | `Z3_l03` | Geopotential height | m | 30 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 67 | `Z3_l04` | Geopotential height | m | 50 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 68 | `Z3_l05` | Geopotential height | m | 70 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 69 | `Z3_l06` | Geopotential height | m | 100 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 70 | `Z3_l07` | Geopotential height | m | 150 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 71 | `Z3_l08` | Geopotential height | m | 200 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 72 | `Z3_l09` | Geopotential height | m | 250 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 73 | `Z3_l10` | Geopotential height | m | 300 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 74 | `Z3_l11` | Geopotential height | m | 400 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 75 | `Z3_l12` | Geopotential height | m | 500 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 76 | `Z3_l13` | Geopotential height | m | 600 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 77 | `Z3_l14` | Geopotential height | m | 700 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 78 | `Z3_l15` | Geopotential height | m | 850 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | **0** | **Computed from T (hydrostatic)** |
| 79 | `Z3_l16` | Geopotential height | m | 925 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | **0** | **Computed from T (hydrostatic)** |
| 80 | `Z3_l17` | Geopotential height | m | 1000 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | **0** | **Computed from T (hydrostatic)** |
| 81 | `RELHUM_l00` | Relative humidity | % | 5 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 82 | `RELHUM_l01` | Relative humidity | % | 10 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 83 | `RELHUM_l02` | Relative humidity | % | 20 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 84 | `RELHUM_l03` | Relative humidity | % | 30 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 85 | `RELHUM_l04` | Relative humidity | % | 50 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 86 | `RELHUM_l05` | Relative humidity | % | 70 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 87 | `RELHUM_l06` | Relative humidity | % | 100 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 88 | `RELHUM_l07` | Relative humidity | % | 150 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 89 | `RELHUM_l08` | Relative humidity | % | 200 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 90 | `RELHUM_l09` | Relative humidity | % | 250 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 91 | `RELHUM_l10` | Relative humidity | % | 300 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 92 | `RELHUM_l11` | Relative humidity | % | 400 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 93 | `RELHUM_l12` | Relative humidity | % | 500 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 94 | `RELHUM_l13` | Relative humidity | % | 600 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 95 | `RELHUM_l14` | Relative humidity | % | 700 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 96 | `RELHUM_l15` | Relative humidity | % | 850 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 97 | `RELHUM_l16` | Relative humidity | % | 925 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 98 | `RELHUM_l17` | Relative humidity | % | 1000 hPa* | **Prognostic** | ✅ | ✅ | 1/99 | 1/99 | same |
| 99 | `PRECT` | Total precipitation rate | m/s | — | **Diagnostic** | — | ✅ | 1/99 | 1/99 | same |
| 100 | `lsm` | Land/sea mask | — | — | **Forcing** | ✅ | — | — | — | same |
| 101 | `topo` | Topography (archive TOPO) | — | — | **Forcing** | ✅ | — | — | — | same |
| 102 | `glacier` | Glacier cover (PCT_GLACIER) | % | — | **Forcing** | ✅ | — | — | — | same |
| 103 | `natveg` | Natural-vegetation cover (PCT_NATVEG) | % | — | **Forcing** | ✅ | — | — | — | same |
| 104 | `sst` | Sea-surface temperature (land = −1.8) | °C | — | **Forcing** | ✅ | — | — | — | same |
| 105 | `solin` | Incoming solar at TOA (archive sol_in) | W/m² | — | **Forcing** | ✅ | — | — | — | same |
| 106 | `ice` | Sea ice (archive ICE) | — | — | **Forcing** | ✅ | — | — | — | same |
| 107 | `SOILWATER_10CM` | Soil water, top 10 cm | — | — | Dropped | — | — | — | — | same |
| 108 | `TSOI_10CM` | Soil temperature, top 10 cm | K | — | Dropped | — | — | — | — | same |

---

## Next run: Z3 at levels 15–17 is no longer learned; it is computed from temperature

**Run:** **E-eq-hooktrain-e40** (EZ).
- **Prereg:** `runs/makani_eval/retrain_e_z3diag_2026-11-30/PREREG.md`, with amendments A1–A3.
- **Code:** `retrain/e-z3diag` @ `a8f2c0f8`, tag `ez-snapshot-2026-11-30`.
- **Smoke:** 7903609, `Z3DIAG_SMOKE_OK`.
- **Submit script:** `submit_ez.sh`.
- **Status:** it was queued once (7903652) and cancelled by the user on 12-01 before it ran. **Not queued now.**

**What changes:** the three lowest geopotential-height channels, **Z3_l15, Z3_l16 and Z3_l17** (nominal 850, 925 and
1000 hPa), stop being learned.
- **Formula (hydrostatic D1):**

      Z3_j = C_Z3_j + Σ_k M_jk (T_k − C_T_k)

  - M is the (R/g)-weighted trapezoid in ln σ from the surface up to level j.
  - C is the pack's 2015–2044 time mean.
  - So Z3_l15 uses T_l15–l17, and so on.
- **Training:** at every step, the network's own Z3_l15–17 output is overwritten with values computed from its
  predicted temperature column (the formula above).
- **Loss:** those three channels get weight 0, so the network is never trained on them. Every other channel keeps 1/99.
- **Rollouts:** the same hook runs (`--z3-hypso-levels 15,16,17`) with the inference dry-air fix on.
- **Channel layout is unchanged.** The three channels stay in the tensor and are still fed back as input, but their
  values always come from the formula. In effect, they are **diagnosed from T rather than predicted.**

**Why:**
- The current best model already applies this hook, but **only at inference** (`hookinf`).
- In 30-yr rollouts, the hook took the surface-pressure error from 12.4 to 1.3 hPa.
- EZ trains the model with the hook in place, so the network never learns a Z3 it will not be allowed to use.

**Everything else is unchanged:**
- The same 98/1/7 channel roles above.
- FSNT and FSNTOA stay prognostic; PRECT stays the only diagnostic.
- Equal weights; the E route (no dry-air constraint in training; dry-air fix at inference).
- The G4E recipe: 4 nodes, batch 32, fp32, 40 epochs, seed 1.

**How it will be judged:**
- **RS:** 8/8 members survive 30 yr.
- **R1:** the QBO is present at e15.
- **R2:** the stratosphere is no worse than the incumbent's.
- **R3:** ln X_fn_noU ≤ +0.140 vs D-eq-hookinf-e40-newdates.
- **R4:** PS error ≤ 2.0 hPa.
