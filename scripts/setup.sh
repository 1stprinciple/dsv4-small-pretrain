#!/bin/bash
# Clones the upstream repos this project depends on. Run once.
set -euo pipefail
cd "$(dirname "$0")/.."

clone() {
  local url=$1 dir=$2
  if [ -d "$dir" ]; then
    echo "[skip] $dir already exists"
  else
    git clone --depth 1 "$url" "$dir"
  fi
}

clone https://github.com/swiss-ai/Megatron-LM.git           Megatron-LM
clone https://github.com/swiss-ai/pretrain-code.git         apertus-pretrain-code
clone https://github.com/swiss-ai/pretrain-data.git         apertus-pretrain-data
clone https://github.com/swiss-ai/apertus-tech-report.git   apertus-tech-report
clone https://github.com/MoonshotAI/Moonlight.git           Moonlight

echo "Done. Next: port Muon into Megatron-LM (see PLAN.md §5) and edit scripts/submit_dsv4_small.sh"
