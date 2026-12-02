#!/bin/bash
# make_bundle.sh <dest> -- the files the solver timing (run_inrow_gcp.sh) needs, with checksums, for upload to a VM's
# own disk (never /tmp/gcs, which every user's VM can read).   bash SQG/gcp/make_bundle.sh <new dir>   (repo root)
# An explicit list, not snapshot_src.py: that also copies o1.2 and model_UViT.py, which this job does not use.
# The checkpoint is uploaded separately. Prints SQG_BUNDLE_OK.
set -eo pipefail
D="${1:?usage: make_bundle.sh <new dir>}"
[ -e "$D" ] && { echo "ERROR SQG_BUNDLE_EXISTS $D"; exit 2; }
O=SQG/analysis/opt
FILES=(SQG/fixed_ring/{A-SQG_data.py,sqg.py,SHA256SUMS}
       SQG/analysis/{profile_solver.py,profile_solver_fp32.py}
       $O/seed1/{run_seed1.py,lean_solver.py}
       $O/inrow/{inrow_probe.py,inrow_step.py,score_inrow.py,test_inrow_math.py,PREDICTIONS_inrow.md}
       $O/tilerows/{tilerows_step.py,test_tilerows_math.py}
       $O/delta/{lean32_precise.py,f32_update.py} $O/taxonomy/lean32_fast.py $O/timestep/if_ab3.py
       $O/seed2/seed2_opt.py $O/nsight/lean32_probes.py       # imported by lean32_precise.py (job 64311486)
       $O/warp/warp_kernels.py
       SQG/midway3/midway_env_extra.py
       SQG/gcp/{run_inrow_gcp.sh,check_sqg_sif.sh,h100_session.sh,vm_preflight.sh})
# SQG_BUNDLE_O12=1: also o1.2 itself and its harness (run_o12_gcp.sh). o12_polaris.py / tilerows_advance.py import
# through sys.path inserts and per-solver branches, so every .py under SQG/analysis is sent (~1.4 MB), not a list.
if [ "${SQG_BUNDLE_O12:-0}" = 1 ]; then
    mapfile -t EXTRA < <(find SQG/analysis -path SQG/analysis/results -prune -o -type f -name '*.py' -print | sort)
    FILES+=(SQG/o1.2-TrainUViT_m16_tendency.py SQG/model_UViT.py "${EXTRA[@]}"
            SQG/gcp/{run_o12_gcp.sh,h100_o12_session.sh,project_o12_gcp.py,PREDICTIONS_gcp_o12.md})
    mapfile -t FILES < <(printf '%s\n' "${FILES[@]}" | awk '!seen[$0]++')
fi
(cd SQG/fixed_ring && sha256sum -c --quiet SHA256SUMS)
for f in "${FILES[@]}"; do
    [ -s "$f" ] || { echo "ERROR SQG_BUNDLE_MISSING $f"; exit 3; }
    mkdir -p "$D/$(dirname "$f")"
    cp -p "$f" "$D/$f"
done
(cd "$D" && sha256sum "${FILES[@]}" > MANIFEST.sha256)
echo "SQG_BUNDLE_OK $D files=${#FILES[@]}"
