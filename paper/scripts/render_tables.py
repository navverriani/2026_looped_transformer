#!/usr/bin/env python3
"""Result tables from tables-data/<name>.data.json and tables-spec/<name>.spec.json: tables/<name>.tex."""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("TABLES_DATA_DIR", os.path.join(HERE, "tables-data"))
SPEC_DIR = os.path.join(HERE, "tables-spec")
OUT_DIR = os.environ.get("TABLES_OUT_DIR", os.path.join(HERE, "tables"))


def _latex_escape(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def _hdr(s, align=None):
    if "\\\\" not in s:
        return f"\\textbf{{{s}}}"
    cell = f"\\makecell[{align}]{{{s}}}" if align in ("l", "r") else f"\\makecell{{{s}}}"
    return f"\\textbf{{{cell}}}"


def _row_label(s):
    if "\\\\" in s:
        return "\\makecell[l]{" + "\\\\".join(_latex_escape(p) for p in s.split("\\\\")) + "}"
    return _latex_escape(s)


def _merge_spans(grid, getval):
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
            break
        if span > 1:
            info[i] = ("start", span)
            for k in conts:
                info[k] = ("cont",)
        i = j
    return info


def _disp(cells, colspec):
    key = colspec["key"]
    if key not in cells:
        return None, "", False
    value = cells[key]
    if value is None:
        return None, colspec.get("missing", "--"), False
    if isinstance(value, str):
        if value == "·":
            return None, value, False
        if "\\\\" in value:
            return None, "\\makecell[l]{" + value + "}", True
        return None, value, True
    num = float(value) * colspec.get("mul", 1.0)
    ba = colspec.get("broken_above")
    if ba is not None and num > ba:
        return num, "broken", False
    return num, "$" + colspec.get("fmt", "{:.1f}").format(num) + "$", False


def _merge_equal_runs(grid, key, barrier=()):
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
            break
        if span > 1:
            info[i] = ("start", span)
            for k in conts:
                info[k] = ("cont",)
        i = j
    return info


def _merge_identical_runs(grid, key, barrier=(), merge_empty=False):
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
            break
        if span > 1:
            info[i] = ("start", span)
            for k in conts:
                info[k] = ("cont",)
        i = j
    return info


def _right_rule(col_align, col_pos):
    tokens = re.findall(r"\|+|[lcrp]", col_align)
    letters = [k for k, t in enumerate(tokens) if not t.startswith("|")]
    if col_pos >= len(letters):
        return "|"
    nxt = letters[col_pos] + 1
    return tokens[nxt] if nxt < len(tokens) and tokens[nxt].startswith("|") else ""


def _boundary_rule(i, label_col, label_spans, cols, col_spans, n_cols_total):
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
    missing = [c["key"] for c in cols if "header" not in c]
    if missing:
        raise ValueError(
            f"table {name!r}: data columns {missing} have no 'header' in the spec's 'columns' ({spec_path}); "
            f"spec every data key, or drop it from the table data"
        )
    label_header = spec.get("label_header", "")
    label_col = not spec.get("no_label_col", False)
    label = spec.get("label")
    float_spec = spec.get("float_spec", "table")
    position = spec.get("position", "tb")
    adjustbox = spec.get("adjustbox", False)
    col_align = spec.get("col_align") or ("|l|" + "r|" * len(cols))
    cline_start = spec.get("cline_start", 2)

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
        if row.get("section"):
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

    label_spans = _merge_spans(grid, lambda g: g[0]) if spec.get("merge_label") else {}
    col_spans = {k: _merge_spans(grid, lambda g, k=k: g[1][k][1]) for k in spec.get("merge_cols", [])}
    barrier = set()
    if spec.get("auto_merge"):
        for ci, c in enumerate(cols):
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
    for c in cols:
        if c.get("merge_identical") and c["key"] not in col_spans:
            runs = _merge_identical_runs(grid, c["key"], barrier=barrier)
            if runs:
                col_spans[c["key"]] = runs

    hspan = {}
    hskip = set()
    col_index = {c["key"]: idx for idx, c in enumerate(cols)}
    for group in spec.get("hmerge_groups", []):
        idxs = [col_index[k] for k in group if k in col_index]
        if len(idxs) != len(group) or idxs != list(range(idxs[0], idxs[0] + len(idxs))):
            continue
        leader = group[0]
        for i, g in enumerate(grid):
            if not isinstance(g, tuple):
                continue
            vstate = col_spans.get(leader, {}).get(i)
            if vstate is not None and vstate[0] != "start":
                continue
            disp = g[1][leader][1]
            if disp in (None, "") or (not g[1][leader][2] and g[1][leader][0] is not None):
                continue
            if any(
                g[1][k][1] != disp
                or (not g[1][k][2] and g[1][k][0] is not None)
                or col_spans.get(k, {}).get(i) != vstate
                for k in group
            ):
                continue
            block = [i]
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

    out = [f"\\begin{{{float_spec}}}[{position}]", "  \\centering"]
    if caption:
        out.append(f"  \\input{{tables-spec/{name}.caption.tex}}")
    if label:
        out.append(f"  \\label{{{label}}}")
    if adjustbox:
        out.append("  \\begin{adjustbox}{max width=\\linewidth}")
    out.append(f"  \\begin{{tabular}}{{{col_align}}}")
    out.append("    \\hline")

    group_levels = [lv for lv in ("supergroup", "group") if any(c.get(lv) for c in cols)]
    if group_levels:
        base = 2 if label_col else 1
        n_hrows = len(group_levels) + 1

        def _grouped(c):
            return any(c.get(lv) for lv in group_levels)

        def _plen(c):
            p = 0
            while p < len(group_levels) and c.get(group_levels[p]):
                p += 1
            return p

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
                    if ungrouped_top and (c["header"].count("\\\\") + 1) > n_hrows:
                        parts = [p.strip() for p in c["header"].split("\\\\")]
                        parts = parts[: n_hrows - 1] + [" \\\\ ".join(parts[n_hrows - 1 :])]
                        al = c.get("header_align")
                        mc = f"\\makecell[{al}]" if al in ("l", "r") else "\\makecell"
                        cells.append(f"\\textbf{{{mc}{{{parts[r]}}}}}")
                    else:
                        cells.append(
                            f"\\multirow{{{n_hrows}}}{{*}}{{{_hdr(c['header'], c.get('header_align'))}}}" if r == 0 else ""
                        )
                    pos += 1
                    i += 1
                elif r == _plen(c):
                    span = n_hrows - r
                    namecell = _hdr(c["header"], c.get("header_align"))
                    if span > 1:
                        namecell = f"\\multirow{{{span}}}{{*}}{{{namecell}}}"
                    cells.append(namecell)
                    pos += 1
                    i += 1
                elif r < _plen(c):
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
                else:
                    cells.append("")
                    pos += 1
                    i += 1
            line = "    " + " & ".join(cells) + r" \\"
            if r == n_hrows - 1:
                line += r" \hline\hline"
            out.append(line)
            if r < n_hrows - 1 and clines and spec.get("header_rules", True):
                out.append("    " + " ".join(f"\\cline{{{a}-{b}}}" for a, b in clines))
    else:
        hdr = (([_hdr(label_header)] if label_header else [""]) if label_col else []) + [
            _hdr(c["header"], c.get("header_align")) for c in cols
        ]
        out.append("    " + " & ".join(hdr) + r" \\ \hline\hline")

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
        if isinstance(g, str) and g.startswith("SECTION|"):
            if i > 0:
                out.append("    \\hline\\hline")
            out.append(f"    \\multicolumn{{{n_cols_total}}}{{|l|}}{{\\textbf{{{_row_label(g[len('SECTION|'):])}}}}} \\\\")
            last_was_data = True
            continue
        if last_was_data:
            out.append(_boundary_rule(i, label_col, label_spans, cols, col_spans, n_cols_total))
        row_label, cells, _ = g
        last_was_data = True
        lab = _row_label(str(row_label))
        if label_spans.get(i, (None,))[0] == "start":
            lab = f"\\multirow{{{label_spans[i][1]}}}{{*}}{{{lab}}}"
        elif label_spans.get(i) == ("cont",):
            lab = ""
        parts = [lab] if label_col else []
        for c in cols:
            key = c["key"]
            if (i, key) in hskip:
                continue
            disp = cells[key][1]
            cinfo = col_spans.get(key, {}).get(i)
            if cinfo is not None and cinfo[0] == "start":
                disp = f"\\multirow{{{cinfo[1]}}}{{*}}{{{disp}}}"
            elif cinfo == ("cont",):
                disp = ""
            elif best_row.get(key) == i and disp not in ("", "--"):
                if disp.startswith("$") and disp.endswith("$"):
                    disp = "$\\mathbf{" + disp[1:-1] + "}$"
                else:
                    disp = f"\\textbf{{{disp}}}"
            hs = hspan.get((i, key))
            if hs:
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
