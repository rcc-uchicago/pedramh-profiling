# Variables used by the current makani model (2026-12-03)

This covers the current best model, **D-eq-hookinf-e40** (old label T1Z40), from run
`f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4`.

**Sources:**
- The run's `config.json`.
- Pack metadata: `data/e3sm_makani_alldata_production/metadata/data.json`.

**Data:**
- **Simulation:** E3SMv3 (atmosphere model EAMv3), the SSP2-4.5 AMIP run (archive
  `jesswan/AI4SRM/data/E3SMv3_SSP245AMIP_CTL_SST0051_REST0101`).
- **Grid and step:** 1° (180 × 360), 6-h step.
- **Years:** train 2015–2044, validation 2045–2047, test 2048–2049.

**Totals:**
- **Inputs:** 105 = 98 prognostic + 7 forcing.
- **Outputs:** 99 = 98 prognostic + 1 diagnostic.
- **Loss:** equal weights, 1/99 each.

**Not checked:** units and descriptions are standard EAM ones and were not read from the files, nor was whether each
field is a 6-h mean or a snapshot.

## Prognostic: predicted and fed back as the next step's input (98)

### Single-level (8)

| Channel | Description | Units | Notes |
|---|---|---|---|
| PS | Surface pressure | Pa | Dry-air mass conserved in training (route D) |
| TREFHT | Reference-height (2 m) temperature | K | |
| U10 | 10 m wind **speed** | m/s | Flux probe: DROP_CANDIDATE |
| RHREFHT | Reference-height relative humidity | % | |
| PSL | Sea-level pressure | Pa | |
| TMQ | Total precipitable water | kg/m² | |
| FSNT | Net solar flux at model top | W/m² | The design table lists it as diagnostic. Flux probe: KEEP_STATE |
| FSNTOA | Net solar flux at top of atmosphere | W/m² | The design table lists it as diagnostic. Flux probe: KEEP_STATE |

### Multi-level (5 variables × 18 levels = 90)

| Variable | Channels | Description | Units | Notes |
|---|---|---|---|---|
| T | T_l00–T_l17 | Temperature | K | |
| U | U_l00–U_l17 | Zonal wind | m/s | |
| V | V_l00–V_l17 | Meridional wind | m/s | |
| Z3 | Z3_l00–Z3_l17 | Geopotential height | m | **l15–17 are replaced by the hydrostatic hook at inference** (`hookinf`) |
| RELHUM | RELHUM_l00–RELHUM_l17 | Relative humidity | % | |

**Levels are terrain-following (sigma-like), not pressure levels**, despite the hPa labels; the measured correlation of
Z3_l17 with topography over land is 0.979. The nominal labels are 5, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400,
500, 600, 700, 850, 925 and 1000 hPa for l00–l17.

## Diagnostic: predicted only, never fed back (1)

| Channel | Description | Units |
|---|---|---|
| PRECT | Total precipitation rate (convective + large-scale) | m/s |

The loader allows only one diagnostic channel (`n_diagnostic_channels` is pinned to 1 at
`plasim_forcing_dataset.py:320`).

## Forcing: prescribed inputs, never predicted (7)

| Channel | Archive name | Description | Time |
|---|---|---|---|
| lsm | — | Land/sea mask | Invariant |
| topo | TOPO | Topography | Invariant |
| glacier | PCT_GLACIER | Glacier cover (%) | Invariant |
| natveg | PCT_NATVEG | Natural-vegetation cover (%) | Invariant |
| sst | SST | Sea-surface temperature (°C; land filled with −1.8) | Varies |
| solin | sol_in | Incoming solar radiation at top of atmosphere | Varies |
| ice | ICE | Sea ice | Varies |

## In the pack but not used (2)

| Channel | Why |
|---|---|
| SOILWATER_10CM | Dropped (the `nosoil` recipe) |
| TSOI_10CM | Dropped (the `nosoil` recipe; ocean fill 270 K) |

## Compared with the original design (Tables 2 and 3) and with ACE2-EAMv3

- **Forcing: all five design forcings are covered.** We use solin rather than the scalar TSI, and we add glacier and
  natveg.
- **Diagnostics:**
  - only PRECT matches;
  - FSNT and FSNTOA are prognostic here;
  - FSUTOA, FLUT, FSUS, FLUS, FSDS, FLDS, LHFLX and SHFLX are **not in the source archive**. ACE2-EAMv3 has all eight
    as outputs only.
