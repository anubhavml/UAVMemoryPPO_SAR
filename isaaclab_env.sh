# Environment for every command of this repository. In every new terminal, from the Isaac Lab folder:
#   source isaaclab_env.sh
# ENV_NAME=<name> selects another conda environment than env_isaaclab (the one install.sh creates).
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-env_isaaclab}"
# Isaac Sim needs GLIBCXX_3.4.31, which the libstdc++ of Ubuntu 22.04 lacks. Use the one of the environment.
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
