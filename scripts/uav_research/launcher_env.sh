# Shared setup of the GPU launchers of this repository (sourced by them from the Isaac Lab folder, not run alone).
#
# Python environment: if the conda environment env_isaaclab (or $ENV_NAME) is already active, for example after
#   source isaaclab_env.sh, it is used as it is. Otherwise it is activated from the conda installation on the PATH or
#   in ~/miniconda3, ~/anaconda3 or ~/miniforge3.
# GPUs: GPUS="0 1" selects the GPUs (ids as in nvidia-smi). The default is every GPU nvidia-smi lists. The launchers
#   spread their lanes over these GPUs, so one GPU works as well, only more slowly.
# Memory caps: every Isaac Sim job runs in `systemd-run --user --scope` with a memory and time limit. Without a systemd
#   user session the jobs run without these limits, and a warning is printed.
ENV_NAME="${ENV_NAME:-env_isaaclab}"
if [ "${CONDA_DEFAULT_ENV:-}" != "$ENV_NAME" ]; then
  for _f in "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" ~/miniconda3/etc/profile.d/conda.sh \
            ~/anaconda3/etc/profile.d/conda.sh ~/miniforge3/etc/profile.d/conda.sh; do
    [ -f "$_f" ] && { source "$_f"; break; }
  done
  conda activate "$ENV_NAME" || { echo "conda environment $ENV_NAME not found (run install.sh first)" >&2; exit 1; }
fi
# Isaac Sim needs GLIBCXX_3.4.31, which the libstdc++ of Ubuntu 22.04 lacks. Use the one of the environment.
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"

GPUS="${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')}"
GPUS="${GPUS:-0}"
export GPUS  # also read by scheduler.py
read -r -a _GPU_LIST <<< "$GPUS"
gpu_of() { echo "${_GPU_LIST[$(( $1 % ${#_GPU_LIST[@]} ))]}"; }  # gpu_of <lane index>: GPU of that lane

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if ! systemd-run --user --scope -q true > /dev/null 2>&1; then
  echo "systemd-run --user is not available: jobs run without their memory and time limits" >&2
  systemd-run() {  # drop the systemd-run options and run the command itself
    while [ $# -gt 0 ] && [ "${1#-}" != "$1" ]; do
      case "$1" in -p|--property|-E|--setenv|--unit|--slice) shift 2 ;; *) shift ;; esac
    done
    "$@"
  }
fi
