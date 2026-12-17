#!/usr/bin/env bash
set -euo pipefail

RZ=rz
RZ_SETUP=setups/2026-looped-transformer
RZ_ENV=/home/ra717140/py-envs/py3.12-torch2.12-cuda/bin/activate
TABLE_DATA=recipe/i6_experiments/users/zeyer/utils/table_data.py

here="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$here/tables-data"

ssh "$RZ" "cd $RZ_SETUP && source $RZ_ENV && python $TABLE_DATA --refresh-preview output/tables-data-preview"
rsync -avL --delete --exclude='*.manifest.pkl' "$RZ:$RZ_SETUP/output/tables-data-preview/" "$here/tables-data/"

"$here/scripts/render.sh"
