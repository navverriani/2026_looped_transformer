#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
rm -f "$here/tables"/*.tex
python3 "$here/scripts/render_tables.py"
sed -i.bak 's/·/---/g' "$here/tables"/*.tex
rm -f "$here/tables"/*.bak
python3 "$here/scripts/values.py"
python3 "$here/scripts/main_table.py"
python3 "$here/scripts/notes_tables.py"
python3 "$here/scripts/plot_figures.py"
"$here/scripts/tables_to_pdf.sh"
