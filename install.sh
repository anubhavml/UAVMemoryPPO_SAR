#!/bin/bash
# Installs everything needed to train and test the policies: a conda environment with Python 3.11, PyTorch 2.7.0
# (CUDA 12.8), Isaac Sim 5.1.0 (pip), Isaac Lab at the commit this code was built on, rsl-rl-lib 3.0.1, and this code.
# Ends with a short training run as a check.
#
#   bash install.sh [Isaac Lab folder]          default: ../IsaacLab, next to this repository
#
# Needs Ubuntu 22.04 or newer (GLIBC 2.35+), an NVIDIA GPU with driver 570 or newer, Miniconda or Anaconda, git,
# cmake and a C++ compiler (sudo apt install git cmake build-essential), and about 40 GB of disk space.
# Downloads about 15 GB. Can be run again on its own install: finished steps are skipped or repeated without harm.
# Pointed at an existing conda environment or Isaac Lab folder, it changes them (package versions, Isaac Lab commit,
# train.py and play.py); see README section 2. The defaults create a new folder and environment.
# ENV_NAME=<name> bash install.sh uses another environment name than env_isaaclab.
set -e
REPO=$(cd "$(dirname "$0")" && pwd)
LAB=$(realpath -m "${1:-$REPO/../IsaacLab}")
ENV=${ENV_NAME:-env_isaaclab}
COMMIT=3d493f8a40c2e029d629b56fd1d45852563c34c9
step() { echo; echo "=== $*"; }
fail() { echo "ERROR: $*"; exit 1; }

step "Checking the system"
command -v nvidia-smi > /dev/null || fail "no NVIDIA driver found (nvidia-smi is missing)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
command -v conda > /dev/null || fail "conda not found. Install Miniconda first: https://www.anaconda.com/docs/getting-started/miniconda/main"
for c in git cmake g++; do command -v $c > /dev/null || fail "$c is missing: sudo apt install git cmake build-essential"; done
G=$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$')
[ "$(printf '%s\n' 2.35 "$G" | sort -V | head -1)" = 2.35 ] || fail "GLIBC $G found, Isaac Sim needs 2.35 or newer (Ubuntu 22.04+)"

step "Conda environment $ENV with Python 3.11"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | awk '{print $1}' | grep -qx "$ENV" || conda create -y -n "$ENV" -c conda-forge --override-channels python=3.11
conda activate "$ENV"
# Isaac Sim needs a libstdc++ with GLIBCXX_3.4.31, newer than the one of Ubuntu 22.04
conda install -y -c conda-forge --override-channels libstdcxx-ng=14.1.0 libgcc-ng=14.1.0
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"

step "PyTorch 2.7.0 with CUDA 12.8, and Isaac Sim 5.1.0"
pip install --upgrade pip
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

step "Isaac Lab at commit $COMMIT in $LAB"
[ -d "$LAB/.git" ] || git clone https://github.com/isaac-sim/IsaacLab.git "$LAB"
[ "$(git -C "$LAB" rev-parse HEAD)" = $COMMIT ] || git -C "$LAB" checkout $COMMIT

step "Copying this code into Isaac Lab"
cp -r "$REPO/scripts" "$REPO/source" "$LAB/"
cp "$REPO/isaaclab_env.sh" "$LAB/"
cd "$LAB"

step "Isaac Lab extensions and rsl-rl-lib 3.0.1"
# Isaac Lab pins flatdict 4.0.1, whose setup script imports pkg_resources. setuptools 81 and newer no longer ship
# pkg_resources, so flatdict is built first with an older setuptools and without build isolation.
pip install "setuptools<81"
pip install --no-build-isolation flatdict==4.0.1
./isaaclab.sh --install rsl_rl
python -c "import isaaclab" 2> /dev/null || fail "the Isaac Lab extensions were not installed (see the pip output above)"
pip install rsl-rl-lib==3.0.1 tensordict==0.12.4

step "Making rsl-rl-lib 3.0.1 work with tensordict 0.12"
F=$(python -c "import os, rsl_rl; print(os.path.join(os.path.dirname(rsl_rl.__file__), 'utils', 'utils.py'))")
sed -i 's/if "policy" in obs:/if "policy" in obs.keys():/' "$F"
grep -q 'if "policy" in obs.keys():' "$F" || fail "could not change $F"

step "Check: 2 training iterations of the GRU with DC-λ in 64 environments"
echo "The first start of Isaac Sim loads its extensions (up to 10 minutes) and asks you to accept the NVIDIA"
echo "Omniverse license agreement."
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-UAV-SAR-Arena12-Direct-v0 \
    --agent rsl_rl_gru_dualclip_lamsched_cfg_entry_point --num_envs 64 --max_iterations 2 --seed 1 --headless \
    agent.experiment_name=install_check
ls logs/rsl_rl/install_check/*/model_1.pt > /dev/null 2>&1 || fail "the check run did not save a checkpoint"

step "Done"
echo "Isaac Lab with this code is in $LAB. In every new terminal run"
echo "    cd $LAB && source isaaclab_env.sh"
echo "The check run is in $LAB/logs/rsl_rl/install_check/ and can be deleted."
