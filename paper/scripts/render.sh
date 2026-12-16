#!/usr/bin/env bash
# Render ./tables/*.tex, the numbers of the text and the plots in ./figures/ from ./tables-data/, no connection needed.
#
# Usage: scripts/render.sh
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
rm -f "$here/tables"/*.tex
python3 "$here/scripts/render_tables.py"
# a pending cell (the dot of the preview) is written as ---
sed -i.bak 's/·/---/g' "$here/tables"/*.tex
rm -f "$here/tables"/*.bak
python3 "$here/scripts/values.py"
# the main table of report.tex, and the tables and the plot from the notes of the Kuma and maze runs
python3 "$here/scripts/main_table.py"
python3 "$here/scripts/notes_tables.py"
python3 "$here/scripts/plot_figures.py"
"$here/scripts/tables_to_pdf.sh"
