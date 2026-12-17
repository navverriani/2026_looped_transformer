#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
src="${TABLES_SRC:-$here/tables}"
out="${TABLES_PDF_OUT:-$here/tables-pdf}"
mkdir -p "$out"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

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
    echo '\usepackage{pifont}\newcommand{\cmark}{\ding{51}}\newcommand{\xmark}{\ding{55}}'
    echo '\usepackage[paperwidth=15cm,paperheight=29.7cm,margin=1cm]{geometry}'
    echo '\usepackage{cleveref}'
    echo '\pagestyle{empty}'
    echo '\makeatletter\setlength{\@fptop}{0pt}\makeatother'
    echo '\setlength{\tabcolsep}{4pt}'
    echo '\begin{document}'
    echo "\\input{$tex}"
    echo '\end{document}'
  } >"$wrap"

  if pdflatex -interaction=nonstopmode -halt-on-error -synctex=1 -output-directory "$tmp" "$wrap" >/dev/null 2>&1; then
    cp "$tmp/$name.pdf" "$out/$name.pdf"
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
