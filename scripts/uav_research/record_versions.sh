#!/usr/bin/env bash
# Write ENVIRONMENT_LOCK.md: every version a methods section needs.
# Run inside the env_isaaclab conda env from the IsaacLab root:
#   bash scripts/uav_research/record_versions.sh
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/ENVIRONMENT_LOCK.md"
cd "$ROOT"
PY=python
command -v "$PY" >/dev/null || PY=python3
RSL_DIR="$($PY -c 'import rsl_rl,os;print(os.path.dirname(rsl_rl.__file__))' 2>/dev/null)"
{
  echo "# Environment lock"
  echo
  echo "Generated $(date -u +%Y-%m-%dT%H:%MZ) by scripts/uav_research/record_versions.sh. Regenerate before every experimental batch and commit it with the batch tag."
  echo
  echo "| Item | Value |"
  echo "|---|---|"
  echo "| Isaac Lab commit | \`$(git rev-parse HEAD)\` |"
  echo "| Isaac Lab describe | \`$(git describe --tags --always --dirty)\` |"
  echo "| Upstream base (origin/main merge-base) | \`$(git merge-base HEAD origin/main 2>/dev/null)\` |"
  echo "| isaaclab extension | $(grep -m1 '^version' source/isaaclab/config/extension.toml | cut -d'"' -f2) |"
  echo "| Isaac Sim | $($PY -m pip show isaacsim 2>/dev/null | grep ^Version | cut -d' ' -f2) (pip, in env_isaaclab) |"
  echo "| Python | $($PY -c 'import sys;print(sys.version.split()[0])') |"
  echo "| PyTorch / CUDA | $($PY -c 'import torch;print(torch.__version__, "/", torch.version.cuda)' 2>/dev/null) |"
  echo "| rsl-rl-lib | $($PY -m pip show rsl-rl-lib 2>/dev/null | grep ^Version | cut -d' ' -f2) |"
  echo "| tensordict | $($PY -m pip show tensordict 2>/dev/null | grep ^Version | cut -d' ' -f2) |"
  echo "| gymnasium | $($PY -m pip show gymnasium 2>/dev/null | grep ^Version | cut -d' ' -f2) |"
  echo "| GPU / driver | $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort -u | tr '\n' ';') |"
  echo
  echo "## rsl_rl site-packages patches (outside git)"
  echo
  echo "rsl_rl is installed from PyPI, so local edits to it are NOT in this repository. SHA-256 of the installed files:"
  echo
  echo '```'
  (cd "$RSL_DIR" && find . -name '*.py' -not -path '*/__pycache__/*' | sort | xargs sha256sum)
  echo '```'
  echo
  echo "Known local patch: \`rsl_rl/utils/utils.py\` line 242 uses \`if \"policy\" in obs.keys():\` instead of \`if \"policy\" in obs:\` (tensordict 0.12 membership). Re-apply after any reinstall."
  echo
  echo "## Launch notes"
  echo
  echo "- \`source isaaclab_env.sh\` (or \`conda activate env_isaaclab\` and \`export LD_PRELOAD=\$CONDA_PREFIX/lib/libstdc++.so.6\`): the system libstdc++ of Ubuntu 22.04 lacks GLIBCXX_3.4.31, which Isaac Sim needs."
} > "$OUT"
echo "Wrote $OUT"
