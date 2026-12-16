#!/usr/bin/env bash
# Compile each auto-generated result table (tables/*.tex) into a standalone one-page PDF in tables/pdf/,
# so each table can be eyeballed individually without building the whole paper.
#
# Run scripts/sync_tables.sh first to pull the latest table data from FZJ.
#
# Usage: scripts/tables_to_pdf.sh
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
# src/out are env-overridable (default tables -> tables-pdf).
src="${TABLES_SRC:-$here/tables}"
# Output OUTSIDE tables/ -- sync_tables.sh runs rsync --delete on tables/ and would otherwise wipe these.
out="${TABLES_PDF_OUT:-$here/tables-pdf}"
mkdir -p "$out"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# Compile from the repo root so the tables' relative \input{tables-spec/<name>.caption.tex} resolves.
cd "$here"

ok=0
fail=0
for tex in "$src"/*.tex; do
  name="$(basename "$tex" .tex)"
  wrap="$tmp/$name.tex"
  {
    echo '\documentclass{article}'
    echo '\usepackage{booktabs,multirow,makecell,array,amssymb}'
    echo '\usepackage{adjustbox}'
    # the check / cross marks of the tables, same macros as the paper preamble
    echo '\usepackage{pifont}\newcommand{\cmark}{\ding{51}}\newcommand{\xmark}{\ding{55}}'
    # Narrow page (linewidth ~13cm) so oversized tables visibly shrink via adjustbox;
    # tall so nothing overflows vertically.
    echo '\usepackage[paperwidth=15cm,paperheight=29.7cm,margin=1cm]{geometry}'
    echo '\usepackage{cleveref}'
    echo '\pagestyle{empty}'
    # Pin full-page floats (the table[tb]) to the top instead of vertically centering them
    # (default \@fptop carries a \vfil).
    # Preamble-only; the table .tex is untouched.
    echo '\makeatletter\setlength{\@fptop}{0pt}\makeatother'
    echo '\setlength{\tabcolsep}{4pt}'
    echo '\begin{document}'
    echo "\\input{$tex}"
    echo '\end{document}'
  } >"$wrap"

  if pdflatex -interaction=nonstopmode -halt-on-error -synctex=1 -output-directory "$tmp" "$wrap" >/dev/null 2>&1; then
    cp "$tmp/$name.pdf" "$out/$name.pdf"
    # Preserve SyncTeX so the PDF viewer can reverse-sync (ctrl+click -> LaTeX source). Compiled
    # from the repo root ($here), so the table's \input paths (tables/, tables-spec/) resolve.
    cp "$tmp/$name.synctex.gz" "$out/$name.synctex.gz" 2>/dev/null || true
    echo "  ok:   $name.pdf"
    ok=$((ok + 1))
  else
    cp "$tmp/$name.log" "$out/$name.log" 2>/dev/null || true
    echo "  FAIL: $name (see $out/$name.log)"
    fail=$((fail + 1))
  fi
done

echo "Done: $ok PDF(s) -> $out  ($fail failed)"
