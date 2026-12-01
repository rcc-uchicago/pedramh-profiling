#!/bin/bash
# vm_stage_image.sh <image name without .sif> -- on a Skyway VM (a GPU is not needed): verify the uploaded image,
# open it with the VM's Apptainer, import its CPU packages, then save it to /tmp/gcs/<user>/images and verify the copy.
#   ssh ... <user>@<ip> bash -s -- sqg_env_<jobid> < SQG/gcp/vm_stage_image.sh
# Only the package image goes to /tmp/gcs (a bucket shared by every user's VM): never solver code or data. Nothing
# already there is overwritten. The GPU parts (driver, --nv, Warp, cuFFT) are NOT checked here: check_sqg_sif.sh.
# End token: SQG_IMAGE_STAGED.
set -eo pipefail
N="${1:?image name}"
cd "$HOME"
sha256sum -c "$N.sha256"
time apptainer exec --cleanenv --no-home "$N.sif" python - <<'EOF'
import sys
import h5py, netCDF4, numpy, scipy, timm, torch
import jax, jaxlib, pyqg_jax
print("python", sys.version.split()[0], "numpy", numpy.__version__, "jax", jax.__version__, "jaxlib", jaxlib.__version__,
      "torch", torch.__version__, "timm", timm.__version__)
assert (jax.__version__, torch.__version__.split("+")[0], numpy.__version__) == ("0.4.28", "2.3.1", "1.26.4")
print("SQG_IMAGE_CPU_IMPORT_OK (no GPU checks)")
EOF
D="/tmp/gcs/$USER/images"
mkdir -p "$D"
if [ -e "$D/$N.sif" ]; then
    echo "already in $D: not overwritten"
else
    cp "$N.sif" "$D/$N.sif.part"
    mv -n "$D/$N.sif.part" "$D/$N.sif"
    cp -n "$N.sha256" "$D/"
fi
time (cd "$D" && sha256sum -c "$N.sha256")                 # also times one full read: about what an H100 VM would pay
ls -la "$D"
echo "SQG_IMAGE_STAGED $D/$N.sif"
