#!/usr/bin/env bash
# Sync the table data from the RZ setup into ./tables-data/, then render tables, figures and one PDF per table.
# Data: tables() (LibriSpeech) and loquacious_tables() (loq-*) in sis_recipe/looped_transformer_david.py, see README.
#
# Usage: scripts/sync_tables.sh
set -euo pipefail

RZ=rz  # ssh config Host alias
RZ_SETUP=setups/2026-looped-transformer
RZ_ENV=/home/ra717140/py-envs/py3.12-torch2.12-cuda/bin/activate
TABLE_DATA=recipe/i6_experiments/users/zeyer/utils/table_data.py

here="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$here/tables-data"

# every cell again from the finished jobs on disk, a pending cell gives the dot
ssh "$RZ" "cd $RZ_SETUP && source $RZ_ENV && python $TABLE_DATA --refresh-preview output/tables-data-preview"
rsync -avL --delete --exclude='*.manifest.pkl' "$RZ:$RZ_SETUP/output/tables-data-preview/" "$here/tables-data/"

"$here/scripts/render.sh"
