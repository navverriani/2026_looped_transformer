#!/usr/bin/env python3
"""Render the paper's result tables locally from data + authored presentation.

This is the *presentation* half of the data/presentation split
(the *data* half is ``tables-data/<name>.data.json``, synced from RZ by scripts/sync_tables.sh).
For each table:

    tables-data/<name>.data.json   <- numbers (synced from RZ; structure + raw values + layout)
    tables-spec/<name>.spec.json   <- authored: col headers, units (mul/fmt), col-align, label, flags
    tables-spec/<name>.caption.tex <- authored: caption prose (plain LaTeX, our formatting rules)
        -> tables/<name>.tex        (\\input by the paper)

Because presentation lives here and not in the Sis graph,
tweaking a caption or header is a one-second local re-render -- no manager restart.
Run after scripts/sync_tables.sh.

Usage: scripts/render_tables.py [name ...]   (default: every tables-data/*.data.json with a spec)
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Data + output dirs are env-overridable (default tables-data -> tables); specs are shared.
DATA_DIR = os.environ.get("TABLES_DATA_DIR", os.path.join(HERE, "tables-data"))
SPEC_DIR = os.path.join(HERE, "tables-spec")
OUT_DIR = os.environ.get("TABLES_OUT_DIR", os.path.join(HERE, "tables"))


def _latex_escape(s):
    # Escape the LaTeX specials that show up in our row labels (model names).
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def _hdr(s, align=None):
    # bold; wrap a multi-line header (contains a literal "\\") in \makecell.
    # Units/arrows that should stay upright are marked explicitly in the spec with {\normalfont ...}
    # (it overrides this outer \textbf), rather than inferred from line position.
    # align ("l"/"r") left/right-aligns a multi-line header to match a left/right-aligned column
    # (plain \makecell centers, which looks wrong above an "l" column).
    if "\\\\" not in s:
        return f"\\textbf{{{s}}}"
    cell = f"\\makecell[{align}]{{{s}}}" if align in ("l", "r") else f"\\makecell{{{s}}}"
    return f"\\textbf{{{cell}}}"


def _row_label(s):
    # row label.
    # A literal "\\" forces a line break -> \makecell[l],
    # left-aligned to match the label column (plain \makecell would center it),
    # each line escaped.
    if "\\\\" in s:
        return "\\makecell[l]{" + "\\\\".join(_latex_escape(p) for p in s.split("\\\\")) + "}"
    return _latex_escape(s)


def _merge_spans(grid, getval):
    # Vertical \multirow spans for one column.
    # A non-empty value followed by empty-valued continuation rows is one span
    # (a \cline between them is fine; an \hline / \hline\hline or a new value ends the span).
    # Returns {grid_index: ("start", n)} for the first row of an n>1 span,
    # and {index: ("cont",)} for the swallowed continuation rows;
    # single rows (n == 1) are left out and render normally.
    info = {}
    n = len(grid)
    i = 0
    while i < n:
        if not isinstance(grid[i], tuple) or getval(grid[i]) in (None, ""):
            i += 1
            continue
        j, span, conts = i + 1, 1, []
        while j < n:
            gj = grid[j]
            if gj == "CLINE":
                j += 1
                continue
            if isinstance(gj, tuple) and getval(gj) in (None, ""):
                conts.append(j)
                span += 1
                j += 1
                continue
            break  # \hline / \hline\hline marker or a new non-empty value ends the span
        if span > 1:
            info[i] = ("start", span)
            for k in conts:
                info[k] = ("cont",)
        i = j
    return info


def _disp(cells, colspec):
    """(numeric value or None, display string, is_literal) for one column's cell in a data row.

    An absent key is an empty cell;
    a present null is a resolved-but-missing value (the column's missing placeholder);
    a string is a literal (method name, "n/a", ...) shown verbatim.
    is_literal marks an authored string cell -- a hyperparameter / label, safe to vertically merge;
    produced numbers and resolved-but-missing cells are never literal
    (equal-looking numbers from separate runs must stay one-per-row).
    """
    key = colspec["key"]
    if key not in cells:
        return None, "", False
    value = cells[key]
    if value is None:
        return None, colspec.get("missing", "--"), False
    if isinstance(value, str):
        if value == "·":  # the preview's pending glyph: shown, but never merged like an authored literal
            return None, value, False
        if "\\\\" in value:  # multi-line cell value -> left-aligned \makecell[l] (plain would center)
            return None, "\\makecell[l]{" + value + "}", True
        return None, value, True
    num = float(value) * colspec.get("mul", 1.0)
    # broken_above: a degenerate result (e.g. the signed-sum DP collapsing on some models)
    # shows up as a WBE far above any real alignment;
    # flag it dynamically as "broken" rather than hardcoding which cells.
    ba = colspec.get("broken_above")
    if ba is not None and num > ba:
        return num, "broken", False
    # Numbers are typeset in math mode so the +/- signs get their proper (equal-width) glyphs
    # and all digits render consistently; "broken" / "n/a" / "--" / literals stay in text mode.
    return num, "$" + colspec.get("fmt", "{:.1f}").format(num) + "$", False


def _merge_equal_runs(grid, key, barrier=()):
    # Vertical \multirow over a run of adjacent rows that carry an IDENTICAL non-empty string-literal
    # (a repeated hyperparameter, e.g. a "CTC" topology cell).
    # Numeric / null / empty cells never merge, so equal-looking produced numbers stay one-per-row.
    # A \cline within a run is fine; an \hline / \hline\hline / a different value / a non-literal cell ends it.
    # barrier: grid indices that may not continue a run (merge_hierarchical: rows where a column
    # further left started a new value), so a merged cell never spans two different outer groups.
    # Same return shape as _merge_spans: {start_index: ("start", n)} + {swallowed_index: ("cont",)}.
    info = {}
    n = len(grid)
    i = 0
    while i < n:
        g = grid[i]
        if not isinstance(g, tuple) or not g[1][key][2] or g[1][key][1] in (None, ""):
            i += 1
            continue
        disp = g[1][key][1]
        j, span, conts = i + 1, 1, []
        while j < n:
            gj = grid[j]
            if gj == "CLINE":
                j += 1
                continue
            if j in barrier:
                break
            if isinstance(gj, tuple) and gj[1][key][2] and gj[1][key][1] == disp:
                conts.append(j)
                span += 1
                j += 1
                continue
            break  # \hline / \hline\hline / a new value / a non-literal cell ends the run
        if span > 1:
            info[i] = ("start", span)
            for k in conts:
                info[k] = ("cont",)
        i = j
    return info


def _merge_identical_runs(grid, key, barrier=(), merge_empty=False):
    # Like _merge_equal_runs, but merges adjacent IDENTICAL non-empty cells regardless of value type
    # (numbers included). Opt-in per column ("merge_identical": true); use only where identical cells
    # are authored-and-intentional (e.g. a constant grid rate), since it also merges equal-looking
    # produced numbers -- which is exactly why numeric cells are otherwise never auto-merged.
    # barrier: as in _merge_equal_runs (merge_hierarchical), so e.g. the update count of one model
    # never merges into the equal count of the next model.
    # merge_empty: authored empty cells merge too (a checkmark column: a run of blanks is one cell);
    # a pending cell (None) never merges.
    info = {}
    n = len(grid)
    i = 0
    while i < n:
        g = grid[i]
        if not isinstance(g, tuple) or g[1][key][1] is None or (g[1][key][1] == "" and not merge_empty):
            i += 1
            continue
        disp = g[1][key][1]
        j, span, conts = i + 1, 1, []
        while j < n:
            gj = grid[j]
            if gj == "CLINE":
                j += 1
                continue
            if j in barrier:
                break
            if isinstance(gj, tuple) and gj[1][key][1] == disp:
                conts.append(j)
                span += 1
                j += 1
                continue
            break  # \hline / \hline\hline / a different value ends the run
        if span > 1:
            info[i] = ("start", span)
            for k in conts:
                info[k] = ("cont",)
        i = j
    return info


def _right_rule(col_align, col_pos):
    """
    :param col_align: the tabular column spec, e.g. "|c|l|c|c||c|"
    :param col_pos: 0-based position of a column among the letters of col_align
    :return: the rule string right of that column ("", "|" or "||")
    """
    tokens = re.findall(r"\|+|[lcrp]", col_align)
    letters = [k for k, t in enumerate(tokens) if not t.startswith("|")]
    if col_pos >= len(letters):
        return "|"
    nxt = letters[col_pos] + 1
    return tokens[nxt] if nxt < len(tokens) and tokens[nxt].startswith("|") else ""


def _boundary_rule(i, label_col, label_spans, cols, col_spans, n_cols_total):
    # Horizontal rule between the previous data row and the data row at grid index i.
    # A column whose \multirow span crosses this boundary (row i is a "cont") is SKIPPED,
    # so the rule never draws through a merged cell; every other column gets a \cline.
    # No column skipped -> a plain \hline (the common flat-table case, unchanged).
    skip = set()
    pos = 1
    if label_col:
        if label_spans.get(i) == ("cont",):
            skip.add(pos)
        pos += 1
    for c in cols:
        if col_spans.get(c["key"], {}).get(i) == ("cont",):
            skip.add(pos)
        pos += 1
    if not skip:
        return "    \\hline"
    segs, a = [], None
    for p in range(1, n_cols_total + 1):
        if p in skip:
            if a is not None:
                segs.append((a, p - 1))
                a = None
        elif a is None:
            a = p
    if a is not None:
        segs.append((a, n_cols_total))
    return "    " + "".join(f"\\cline{{{x}-{y}}}" for x, y in segs)


def render(name):
    data_path = os.path.join(DATA_DIR, f"{name}.data.json")
    spec_path = os.path.join(SPEC_DIR, f"{name}.spec.json")
    cap_path = os.path.join(SPEC_DIR, f"{name}.caption.tex")
    if not os.path.exists(spec_path):
        print(f"  skip {name}: no spec ({spec_path})")
        return False

    with open(data_path) as f:
        data = json.load(f)
    if isinstance(data, list):
        # Flat list-of-row-dicts, the output format of the generic
        # i6_experiments.users.zeyer.utils.table_data.WriteTableDataJob
        # (chunk-align uses that instead of grad-align's manifest/preview job).
        # Normalize to the rich schema: column order from the first row's key order.
        data = {
            "source": "utils.table_data.WriteTableDataJob (flat)",
            "columns": list(data[0].keys()) if data else [],
            "rows": [{"label": "", "cells": row} for row in data],
        }
    with open(spec_path) as f:
        spec = json.load(f)
    caption = ""
    if os.path.exists(cap_path):
        with open(cap_path) as f:
            caption = f.read().strip()

    col_keys = data["columns"]
    colspecs = spec.get("columns", {})
    cols = [{"key": k, **colspecs.get(k, {})} for k in col_keys]
    # every data column needs a spec entry (with a header);
    # fail with the offending keys instead of a bare KeyError deep in the header layout
    missing = [c["key"] for c in cols if "header" not in c]
    if missing:
        raise ValueError(
            f"table {name!r}: data columns {missing} have no 'header' in the spec's 'columns' ({spec_path}); "
            f"spec every data key, or drop it from the table data"
        )
    label_header = spec.get("label_header", "")
    # tables whose leading columns are themselves data (option columns) drop the empty label column.
    label_col = not spec.get("no_label_col", False)
    label = spec.get("label")
    float_spec = spec.get("float_spec", "table")
    position = spec.get("position", "tb")
    adjustbox = spec.get("adjustbox", False)
    col_align = spec.get("col_align") or ("|l|" + "r|" * len(cols))
    # \cline between a model's own method rows starts here (column 1 is the row label);
    # tables with extra leading label columns (Type | Model | ...) push it right so those stay unbroken.
    cline_start = spec.get("cline_start", 2)

    # Resolve every data row to (numeric, display) cells, keeping the layout markers.
    grid = []
    for row in data["rows"]:
        if row.get("cline"):
            grid.append("CLINE")
            continue
        if row.get("hline2"):
            grid.append("HLINE2")
            continue
        if row.get("hline"):
            grid.append(None)
            continue
        if row.get("section"):  # a full-width bold subheading row (e.g. "Cross-attn" / "Grad")
            grid.append("SECTION|" + row["section"])
            continue
        row_cells = row.get("cells", {})
        cells = {c["key"]: _disp(row_cells, c) for c in cols}
        grid.append((row.get("label", ""), cells, row.get("src", {})))

    best_row = {}
    n_cols_total = (1 if label_col else 0) + len(cols)
    for c in cols:
        if c.get("best") in ("min", "max"):
            cand = [
                (i, g[1][c["key"]][0])
                for i, g in enumerate(grid)
                if isinstance(g, tuple) and g[1][c["key"]][0] is not None
            ]
            if cand:
                best_row[c["key"]] = (min if c["best"] == "min" else max)(cand, key=lambda iv: iv[1])[0]

    # \multirow joins: a label/cell value that repeats-as-empty down its rows spans them vertically,
    # so a wrapped (two-line) model name sits centred across its method rows instead of fattening one.
    # Only safe where the spanned rows are separated by \cline (which skips this column); see cline_start.
    label_spans = _merge_spans(grid, lambda g: g[0]) if spec.get("merge_label") else {}
    col_spans = {k: _merge_spans(grid, lambda g, k=k: g[1][k][1]) for k in spec.get("merge_cols", [])}
    # auto_merge: vertically merge any column's repeated string-literal (hyperparameter) cells,
    # by value type -- so a "CTC" topology cell spans its rows, but produced numbers never merge.
    # merge_hierarchical: the first column defines the row groups; a cell in any other column may
    # only continue a merged run within one such group (never across two first-column values).
    barrier = set()
    if spec.get("auto_merge"):
        for ci, c in enumerate(cols):
            # "merge": "all" merges every run of identical cells, blanks included and across the
            # row groups (a checkmark column); "merge": false opts a column out.
            if c["key"] not in col_spans and c.get("merge", True) == "all":
                runs = _merge_identical_runs(grid, c["key"], merge_empty=True)
                if runs:
                    col_spans[c["key"]] = runs
            elif c["key"] not in col_spans and c.get("merge", True):
                runs = _merge_equal_runs(grid, c["key"], barrier=barrier)
                if runs:
                    col_spans[c["key"]] = runs
            if ci == 0 and spec.get("merge_hierarchical"):
                runs = col_spans.get(c["key"], {})
                barrier = {i for i, g in enumerate(grid) if isinstance(g, tuple) and runs.get(i, ("start",))[0] != "cont"}
    # merge_identical: per-column opt-in to merge adjacent identical cells regardless of type (numbers
    # included), for authored constant columns (e.g. a grid rate) that auto_merge would skip.
    for c in cols:
        if c.get("merge_identical") and c["key"] not in col_spans:
            runs = _merge_identical_runs(grid, c["key"], barrier=barrier)
            if runs:
                col_spans[c["key"]] = runs

    # hmerge_groups: contiguous column groups that collapse into a single horizontal \multicolumn
    # in any row where every column in the group carries the IDENTICAL literal display and shares the
    # same vertical span, so a 2-D block (e.g. Voxtral's "too long" over the 2.0 and 3.0 factors)
    # renders as one merged cell instead of the label repeated per column.
    hspan = {}  # (grid_index, leader_key) -> number of columns spanned
    hskip = set()  # (grid_index, key) swallowed by a horizontal span to its left
    col_index = {c["key"]: idx for idx, c in enumerate(cols)}
    for group in spec.get("hmerge_groups", []):
        idxs = [col_index[k] for k in group if k in col_index]
        if len(idxs) != len(group) or idxs != list(range(idxs[0], idxs[0] + len(idxs))):
            continue  # only contiguous groups in column order
        leader = group[0]
        for i, g in enumerate(grid):
            if not isinstance(g, tuple):
                continue
            vstate = col_spans.get(leader, {}).get(i)
            if vstate is not None and vstate[0] != "start":
                continue  # a cont row is handled together with its start
            disp = g[1][leader][1]
            # mergeable = an authored literal OR a resolved-missing placeholder (value None); never a
            # produced number (those must stay one-per-cell, as elsewhere).
            if disp in (None, "") or (not g[1][leader][2] and g[1][leader][0] is not None):
                continue
            # every column in the group must carry the identical mergeable display AND the same vertical span
            if any(
                g[1][k][1] != disp
                or (not g[1][k][2] and g[1][k][0] is not None)
                or col_spans.get(k, {}).get(i) != vstate
                for k in group
            ):
                continue
            block = [i]  # the grid indices of this vertical block (start + its conts)
            if vstate is not None and vstate[0] == "start":
                j = i + 1
                while j < len(grid) and len(block) < vstate[1]:
                    if grid[j] == "CLINE":
                        j += 1
                        continue
                    if isinstance(grid[j], tuple) and col_spans.get(leader, {}).get(j) == ("cont",):
                        block.append(j)
                        j += 1
                        continue
                    break
            for r in block:
                hspan[(r, leader)] = len(group)
                for k in group[1:]:
                    hskip.add((r, k))

    out = [
        "% =====================================================================",
        "% AUTO-GENERATED by scripts/render_tables.py -- DO NOT EDIT THIS FILE.",
        "% Regenerate from (edit these, then re-run render_tables.py / sync_tables_preview.sh):",
        f"%   tables-data/{name}.data.json    -- the numbers (from the Sisyphus graph)",
        f"%   tables-spec/{name}.spec.json     -- columns, units, layout",
        f"%   tables-spec/{name}.caption.tex   -- caption text",
        "% =====================================================================",
    ]
    source = data.get("source")
    if source:
        out.append(f"% data source (Sisyphus recipe): {source}")
        out.append("% per-row comments below map columns -> the registered output name the number comes from")
    out += [f"\\begin{{{float_spec}}}[{position}]", "  \\centering"]
    if caption:
        # The caption is \input from its own file (not inlined) so clicking it in a PDF jumps to the
        # source; \input directly inside \caption{} is fragile, so the authored caption.tex holds the
        # whole \caption{...} command and we \input that at the float level (see _write_caption_files).
        out.append(f"  \\input{{tables-spec/{name}.caption.tex}}")
    if label:
        out.append(f"  \\label{{{label}}}")
    if adjustbox:
        out.append("  \\begin{adjustbox}{max width=\\linewidth}")
    out.append(f"  \\begin{{tabular}}{{{col_align}}}")
    out.append("    \\hline")

    group_levels = [lv for lv in ("supergroup", "group") if any(c.get(lv) for c in cols)]
    if group_levels:
        # Multi-level header: 1-2 grouping rows ("supergroup" above "group") over the column-name row.
        # A column either joins the grouping
        # (a \multicolumn at each level it shares with its neighbours),
        # or is ungrouped -- a \multirow spanning all header rows, its name shown once at the top
        # (e.g. the "Model" / "Align method" column).
        # Contiguous columns merge at a level only when they match on that level AND all coarser ones.
        base = 2 if label_col else 1  # 1-based index of the first data column
        n_hrows = len(group_levels) + 1

        def _grouped(c):
            return any(c.get(lv) for lv in group_levels)

        def _plen(c):
            # depth of a column's grouping path: leading non-empty grouping levels (from the coarsest).
            # A "shallow" group (e.g. "Model" spanning Type|Name in a table that also has a supergroup on
            # other columns) has plen < len(group_levels): its cell spans the remaining grouping rows.
            p = 0
            while p < len(group_levels) and c.get(group_levels[p]):
                p += 1
            return p

        # Ungrouped headers are normally a centred \multirow spanning the header rows. But a header
        # taller than n_hrows lines makes that \multirow overflow into the first data row, so if ANY
        # ungrouped header is that tall, place ALL ungrouped headers in the top row instead (uniformly
        # top-aligned, the row auto-sizes). They still share the top row with the group labels, so
        # there is no orphan group-only row.
        ungrouped_top = any((not _grouped(c)) and (c["header"].count("\\\\") + 1) > n_hrows for c in cols)

        for r in range(n_hrows):
            cells = [""] if label_col else []
            if r == 0 and label_col and label_header:
                cells[0] = f"\\multirow{{{n_hrows}}}{{*}}{{{_hdr(label_header)}}}"
            clines = []
            pos = base
            i = 0
            while i < len(cols):
                c = cols[i]
                border = "|c|" if (pos == base and not label_col) else "c|"
                if not _grouped(c):
                    # ungrouped column: a centred \multirow across the header rows (shares the top row
                    # with the group labels, no orphan group-only row). But if a tall header forced
                    # top placement (ungrouped_top), split it across the rows -- first line in the top
                    # row, the rest in the leaf row -- so the group's leaf labels (e.g. Type/Name) sit
                    # right under the group label rather than below the full-height header (which would
                    # leave an empty trailing row), and no line is clipped into the data.
                    if ungrouped_top and (c["header"].count("\\\\") + 1) > n_hrows:
                        # only a header taller than n_hrows is split (first line up top, rest in the leaf
                        # row); shorter ones stay a centred \multirow below so they don't get a mid gap.
                        # one line per header row, the remaining lines together in the leaf row
                        # (so no header row stays empty between the first and the last line).
                        parts = [p.strip() for p in c["header"].split("\\\\")]
                        parts = parts[: n_hrows - 1] + [" \\\\ ".join(parts[n_hrows - 1 :])]
                        al = c.get("header_align")
                        # Wrap each split part in a \makecell so it centres (or l/r-aligns) rather than
                        # inheriting the column's r-alignment (a bare first line would hug the right).
                        mc = f"\\makecell[{al}]" if al in ("l", "r") else "\\makecell"
                        cells.append(f"\\textbf{{{mc}{{{parts[r]}}}}}")
                    else:
                        cells.append(
                            f"\\multirow{{{n_hrows}}}{{*}}{{{_hdr(c['header'], c.get('header_align'))}}}" if r == 0 else ""
                        )
                    pos += 1
                    i += 1
                elif r == _plen(c):  # the column's own name; if its group is shallow, \multirow it down
                    # so the leaf label (e.g. Type/Name) is vertically centred under its group label,
                    # rather than the group label spanning down -- keeps the Model/Type/Name block
                    # looking the same whether the header has 2 or 3 rows.
                    span = n_hrows - r
                    namecell = _hdr(c["header"], c.get("header_align"))
                    if span > 1:
                        namecell = f"\\multirow{{{span}}}{{*}}{{{namecell}}}"
                    cells.append(namecell)
                    pos += 1
                    i += 1
                elif r < _plen(c):  # an active grouping cell for this column at level r
                    key = tuple(c.get(group_levels[k]) for k in range(r + 1))
                    j = i
                    while j < len(cols) and _plen(cols[j]) > r and (
                        tuple(cols[j].get(group_levels[k]) for k in range(r + 1)) == key
                    ):
                        j += 1
                    span = j - i
                    cells.append(f"\\multicolumn{{{span}}}{{{border}}}{{{_hdr(c.get(group_levels[r]))}}}")
                    clines.append((pos, pos + span - 1))
                    pos += span
                    i = j
                else:  # r > _plen(c): covered by the column name's \multirow from above -> empty
                    cells.append("")
                    pos += 1
                    i += 1
            line = "    " + " & ".join(cells) + r" \\"
            if r == n_hrows - 1:
                line += r" \hline\hline"
            out.append(line)
            # "header_rules": false drops the \cline under a group label (WER / dev / test),
            # the header style of the Interspeech paper
            if r < n_hrows - 1 and clines and spec.get("header_rules", True):
                out.append("    " + " ".join(f"\\cline{{{a}-{b}}}" for a, b in clines))
    else:
        hdr = (([_hdr(label_header)] if label_header else [""]) if label_col else []) + [
            _hdr(c["header"], c.get("header_align")) for c in cols
        ]
        out.append("    " + " & ".join(hdr) + r" \\ \hline\hline")

    # Every adjacent pair of data rows gets a rule:
    # explicit cline/hline markers where the table supplies them,
    # otherwise an automatic \hline (so flat tables separate every row too).
    last_was_data = False
    for i, g in enumerate(grid):
        if g == "CLINE":
            out.append(f"    \\cline{{{cline_start}-{n_cols_total}}}")
            last_was_data = False
            continue
        if g == "HLINE2":
            out.append("    \\hline\\hline")
            last_was_data = False
            continue
        if g is None:
            out.append("    \\hline")
            last_was_data = False
            continue
        if isinstance(g, str) and g.startswith("SECTION|"):  # full-width bold subheading across all columns
            # A section band is set off by a double rule above. The header already ends in \hline\hline,
            # so the first section (i == 0) needs none; a section following a data block emits its own.
            if i > 0:
                out.append("    \\hline\\hline")
            out.append(f"    \\multicolumn{{{n_cols_total}}}{{|l|}}{{\\textbf{{{_row_label(g[len('SECTION|'):])}}}}} \\\\")
            last_was_data = True
            continue
        if last_was_data:
            out.append(_boundary_rule(i, label_col, label_spans, cols, col_spans, n_cols_total))
        row_label, cells, srcrow = g
        last_was_data = True
        if srcrow:
            # one provenance comment per data row: columns grouped by the output name they come from.
            groups = {}
            for k, sname in srcrow.items():
                groups.setdefault(sname, []).append(k)
            prov = "  |  ".join(f"{','.join(ks)} <- {sn}" for sn, ks in groups.items())
            out.append(f"    % {row_label or '(cont.)'}: {prov}")
        lab = _row_label(str(row_label))
        if label_spans.get(i, (None,))[0] == "start":
            lab = f"\\multirow{{{label_spans[i][1]}}}{{*}}{{{lab}}}"
        elif label_spans.get(i) == ("cont",):
            lab = ""
        parts = [lab] if label_col else []
        for c in cols:
            key = c["key"]
            if (i, key) in hskip:
                continue  # swallowed by a horizontal \multicolumn on the leader column
            disp = cells[key][1]
            cinfo = col_spans.get(key, {}).get(i)
            if cinfo is not None and cinfo[0] == "start":
                disp = f"\\multirow{{{cinfo[1]}}}{{*}}{{{disp}}}"
            elif cinfo == ("cont",):
                disp = ""
            elif best_row.get(key) == i and disp not in ("", "--"):
                # bold the best cell; a math-wrapped number ($...$) needs \mathbf inside the math,
                # since \textbf does not reach math content.
                if disp.startswith("$") and disp.endswith("$"):
                    disp = "$\\mathbf{" + disp[1:-1] + "}$"
                else:
                    disp = f"\\textbf{{{disp}}}"
            hs = hspan.get((i, key))
            if hs:
                # \multicolumn right rule = the col_align rule after the last spanned column ("|" or "||"),
                # so a double rule next to the span survives in that row.
                rule = _right_rule(col_align, col_index[key] + hs - 1 + (1 if label_col else 0))
                disp = f"\\multicolumn{{{hs}}}{{c{rule}}}{{{disp}}}"
            parts.append(disp)
        out.append("    " + " & ".join(parts) + r" \\")
    out.append("    \\hline")
    out.append("  \\end{tabular}")
    if adjustbox:
        out.append("  \\end{adjustbox}")
    out.append(f"\\end{{{float_spec}}}")
    out.append("")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{name}.tex"), "wt") as f:
        f.write("\n".join(out))
    print(f"  ok   {name}.tex")
    return True


def main():
    names = sys.argv[1:]
    if not names:
        names = sorted(
            fn[: -len(".data.json")] for fn in os.listdir(DATA_DIR) if fn.endswith(".data.json")
        )
    ok = 0
    for name in names:
        if render(name):
            ok += 1
    print(f"Done: {ok}/{len(names)} table(s) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
