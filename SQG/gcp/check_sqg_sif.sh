#!/bin/bash
# check_sqg_sif.sh <image.sif> <out dir> -- GPU check of a finished image on a Skyway L4 VM. It never builds: the
# image comes from build_sqg_sif_midway.sh (a Midway compute node). Run from the bundle root (make_bundle.sh).
# Token: SQG_SIF_L4_OK = mathdx 1, the tile FFT within tolerance, cuFFT 11002 and one GPU in torch and jax, with only
# the two H100-name checks failing (expected on an L4). No timing from this VM is a result.
set -eo pipefail
SIF="$(realpath "$1")"; OUT="$(realpath -m "$2")"
[ -s "$SIF" ] || { echo "ERROR SQG_SIF_MISSING $SIF"; exit 2; }
mkdir -p "$OUT/tmp"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$OUT/gpu.csv"
apptainer exec --nv --cleanenv --no-home --bind "$PWD:/src:ro" --bind "$OUT:/out" --pwd /src \
    --env TMPDIR=/out/tmp,WARP_CACHE_PATH=/out/tmp/warp_cache,PYTHONDONTWRITEBYTECODE=1 "$SIF" \
    python SQG/midway3/midway_env_extra.py --out /out --warp-path /opt/pylibs/warp-1.17.0 \
    --nvmath-path /opt/pylibs/nvmath-1.0.0 --expect-gpus 1 2>&1 | tee "$OUT/midway_env_extra.log" || true
python3 - "$OUT/midway_env_extra.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
ok = (r.get("warp", {}).get("mathdx") == 1 and r.get("tile_fft", {}).get("rel_l2_vs_torch", 1) <= 1e-5
      and r.get("nvmath", {}).get("cufft_version") == 11002
      and set(r["failures"]) <= {"TORCH_GPUS", "JAX_DEVICES"}
      and len(r["torch_gpus"]) == 1 and len(r["jax_devices"]) == 1 and r["jax_devices"][0].startswith("gpu"))
print("gpus", r["torch_gpus"], r["jax_devices"], "failures", r["failures"])
print("SQG_SIF_L4_OK" if ok else "ERROR SQG_SIF_CHECK")
sys.exit(not ok)
EOF
