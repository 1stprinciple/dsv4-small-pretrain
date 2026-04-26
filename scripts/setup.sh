#!/bin/bash
# Initialize the vendored submodules. Run once after cloning this repo.
set -euo pipefail
cd "$(dirname "$0")/.."

git submodule update --init --recursive --depth 1

echo "Done. Next: port Muon into Megatron-LM (see PLAN.md §5) and edit scripts/submit_dsv4_small.sh"
