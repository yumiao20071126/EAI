#!/usr/bin/env python3
"""Aggregate evaluation records and draw the success-rate chart for the mid-term report.

Reads every ``*.json`` file in the results directory (SPEC schema; a file may hold one
record, a list of records, or ``{"records": [...]}``) and maps the free-form ``method``
strings onto the rows configured in ``content.json`` (``methods`` and ``ablations``,
matched by ``key`` or any entry of ``aliases`` after normalisation: lower-case, runs of
non-alphanumerics -> "_").

Only test-seed records are used (seeds inside ``test_seeds`` of content.json, default
100000-100099). Nothing is ever imputed: a (method, task, condition) cell without a valid
record stays missing ("-" in the tables, no bar in the chart).

Outputs (default ``report/build/``):
  results_table.json        cell data (k, n, rate, Wilson 95% CI, source) + skipped records
  results_table.md          human-readable tables and diagnostics
  success_rates.pdf / .png  grouped bar chart, success rate per method/task/condition

Usage:
  /home/qhhu/yushi/proj/.venv/bin/python /home/qhhu/yushi/proj/report/make_figures.py \
      [--results-dir DIR] [--out-dir DIR] [--width PT --height PT]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONTENT = HERE / "content.json"
Z95 = 1.959963984540054
DASH = "–"  # en dash used for missing cells

# Chart chrome (dataviz reference palette, light surface)
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

CONDITION_ALIASES = {
    "nominal": "nominal", "none": "nominal", "nom": "nominal", "clean": "nominal",
    "real_perturb": "real_perturb", "real": "real_perturb", "perturb": "real_perturb",
    "perturbed": "real_perturb", "pert": "real_perturb", "real_perturbed": "real_perturb",
    "realperturb": "real_perturb",
    "hard_perturb": "hard_perturb", "hard": "hard_perturb", "hard_perturbed": "hard_perturb", "hardperturb": "hard_perturb",
}


# --------------------------------------------------------------------------- helpers
def norm_key(s) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (returns fractions in [0, 1])."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # clamp: rounding can put a bound a hair past p when k = 0 or k = n
    return (max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half)))


def load_content(path=DEFAULT_CONTENT) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_path(p, base: Path = HERE) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (base / p).resolve()


def tasks_of(content) -> list[tuple[str, str]]:
    return [tuple(t) for t in content.get("tasks", [["lift", "Lift"], ["stack", "Stack"], ["sort", "Sort"]])]


def conditions_of(content) -> list[dict]:
    default = [{"key": "nominal", "short": "Nom.", "long": "Nominal"},
               {"key": "real_perturb", "short": "Pert.", "long": "Perturbed"}]
    return content.get("conditions", default)


def all_rows(content) -> list[dict]:
    """Every row whose records are collected: main methods, ablations and hidden rows (``extra_methods``:
    the individual training runs behind a multi-run mean row, replicate ablations, extra models)."""
    return list(content.get("methods", [])) + list(content.get("ablations", [])) + list(content.get("extra_methods", []))


def method_index(content) -> dict[str, str]:
    """Normalised alias -> row key. Raises on ambiguous aliases."""
    idx: dict[str, str] = {}
    for row in all_rows(content):
        names = [row["key"], *row.get("aliases", [])]
        if row in content.get("methods", []):
            names.append(row["label"])  # e.g. "Rule-based visual IK" -> rule_based_visual_ik
        for name in names:
            nk = norm_key(name)
            if nk in idx and idx[nk] != row["key"]:
                raise ValueError(f"alias '{name}' maps to both '{idx[nk]}' and '{row['key']}' in content.json")
            idx[nk] = row["key"]
    return idx


# --------------------------------------------------------------------------- loading
def iter_records(results_dir: Path):
    """Yield (record, source_str, mtime, order) for every record dict in results_dir/*.json."""
    order = 0
    for path in sorted(glob.glob(str(results_dir / "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # unreadable / partially written file
            yield None, f"{os.path.basename(path)}", 0.0, order, f"unreadable JSON ({e.__class__.__name__}: {e})"
            order += 1
            continue
        mtime = os.path.getmtime(path)
        if isinstance(data, dict) and "method" not in data:
            for key in ("records", "results", "evals"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        items = data if isinstance(data, list) else [data]
        for i, rec in enumerate(items):
            src = f"{os.path.basename(path)}" + (f"#{i}" if isinstance(data, list) else "")
            if not isinstance(rec, dict):
                yield None, src, mtime, order, "not a JSON object"
            else:
                yield rec, src, mtime, order, None
            order += 1


def _seed_status(rec: dict, lo: int, hi: int, allow_missing: bool):
    seeds = rec.get("seeds")
    if seeds is None:
        return (True, "no 'seeds' field (accepted: --allow-missing-seeds)") if allow_missing else \
               (False, "no 'seeds' field (cannot verify test seeds)")
    try:
        if isinstance(seeds, dict):
            seeds = [seeds.get("start", seeds.get("lo")), seeds.get("end", seeds.get("hi"))]
        vals = [int(s) for s in seeds]
    except Exception:
        return False, f"unparseable seeds {seeds!r}"
    if not vals:
        return False, "empty seeds"
    if min(vals) < lo or max(vals) > hi:
        return False, f"seeds {min(vals)}-{max(vals)} outside test range {lo}-{hi}"
    full = (len(vals) == 2 and vals[0] == lo and vals[1] == hi) or sorted(set(vals)) == list(range(lo, hi + 1))
    if not full:
        return False, f"partial test range {min(vals)}-{max(vals)} (need exactly {lo}-{hi})"
    return True, None


def aggregate(content: dict, results_dir, allow_missing_seeds: bool = False) -> dict:
    """Collect test-seed records into cells[row_key][task][condition]."""
    results_dir = Path(results_dir)
    lo, hi = content.get("test_seeds", [100000, 100099])
    idx = method_index(content)
    task_keys = {norm_key(t): t for t, _ in tasks_of(content)}
    cond_keys = {c["key"] for c in conditions_of(content)}
    cells: dict = {}
    skipped, unmatched, duplicates, notes = [], {}, [], []
    non_test: dict = {}
    excluded = set(content.get("results_exclude", []))
    files = sorted(os.path.basename(p) for p in glob.glob(str(results_dir / "*.json")))

    for rec, src, mtime, order, err in iter_records(results_dir):
        if src.split("#")[0] in excluded:
            continue
        if err:
            skipped.append({"source": src, "reason": err})
            continue
        ok, why = _seed_status(rec, lo, hi, allow_missing_seeds)
        if not ok:  # validation / dev records are expected in results/: count them, never use them
            if rec.get("seeds") is not None and "outside test range" in (why or ""):
                non_test[src.split("#")[0]] = non_test.get(src.split("#")[0], 0) + 1
            else:
                skipped.append({"source": src, "reason": why})
            continue
        if why:
            notes.append(f"{src}: {why}")
        raw_method = rec.get("method")
        key = idx.get(norm_key(raw_method)) if raw_method is not None else None
        if key is None:
            unmatched.setdefault(str(raw_method), []).append(src)
            continue
        task = task_keys.get(norm_key(rec.get("task", "")))
        if task is None:
            skipped.append({"source": src, "reason": f"unknown task {rec.get('task')!r}"})
            continue
        cond = CONDITION_ALIASES.get(norm_key(rec.get("condition", "")))
        if cond is None or cond not in cond_keys:
            skipped.append({"source": src, "reason": f"unknown condition {rec.get('condition')!r}"})
            continue
        # counts -------------------------------------------------------------
        n = rec.get("episodes")
        k = rec.get("successes")
        try:
            n = int(n) if n is not None else None
            if k is None and rec.get("success_rate") is not None and n:
                k_float = float(rec["success_rate"]) * n
                if abs(k_float - round(k_float)) > 1e-6:
                    raise ValueError("success_rate * episodes is not an integer")
                k = int(round(k_float))
            k = int(k) if k is not None else None
        except Exception as e:
            skipped.append({"source": src, "reason": f"bad counts ({e})"})
            continue
        if n is None or k is None or n <= 0 or not (0 <= k <= n):
            skipped.append({"source": src, "reason": f"missing/invalid successes={k!r} episodes={n!r}"})
            continue
        if rec.get("success_rate") is not None and abs(float(rec["success_rate"]) - k / n) > 0.006:
            notes.append(f"{src}: success_rate {rec['success_rate']} != successes/episodes {k}/{n}; using counts")
        ci = wilson(k, n)
        entry = {
            "k": k, "n": n, "rate": k / n, "ci95": [ci[0], ci[1]],
            "avg_steps_success": rec.get("avg_steps_success"),
            "method_raw": raw_method, "source": src, "_rank": (mtime, order),
        }
        slot = cells.setdefault(key, {}).setdefault(task, {})
        prev = slot.get(cond)
        if prev is not None:  # never choose between duplicates: the builders refuse to run (see check_duplicates)
            duplicates.append({"cell": f"{key}/{task}/{cond}", "sources": [prev["source"], entry["source"]],
                               "k_n": [f"{prev['k']}/{prev['n']}", f"{entry['k']}/{entry['n']}"]})
        else:
            slot[cond] = entry
    for by_task in cells.values():
        for by_cond in by_task.values():
            for e in by_cond.values():
                e.pop("_rank", None)
    return {
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "results_dir": str(results_dir), "files": files, "test_seeds": [lo, hi],
        "cells": cells, "skipped": skipped, "unmatched_methods": unmatched,
        "duplicates": duplicates, "notes": notes, "non_test_records": non_test, "excluded_files": sorted(excluded),
    }


def check_duplicates(agg: dict):
    """Duplicate (method, task, condition) test records are an error: fix results/ or results_exclude."""
    if agg["duplicates"]:
        lines = [f"  {d['cell']}: {d['sources'][0]} ({d['k_n'][0]}) vs {d['sources'][1]} ({d['k_n'][1]})"
                 for d in agg["duplicates"]]
        raise SystemExit("ERROR: duplicate test records (refusing to pick one):\n" + "\n".join(lines))


def get_cell(agg: dict, key: str, task: str, cond: str):
    return agg["cells"].get(key, {}).get(task, {}).get(cond)


def row_cell(agg: dict, row: dict, task: str, cond: str):
    """Cell of a table row. A row with "runs": [keys...] is the MEAN over independent training runs; it is
    only defined when every run has the cell (k/n of each run kept in "runs"; min/max for the range)."""
    runs = row.get("runs")
    if not runs:
        return get_cell(agg, row["key"], task, cond)
    cs = [get_cell(agg, k, task, cond) for k in runs]
    if any(c is None for c in cs):
        return None
    rates = [c["rate"] for c in cs]
    steps = [c.get("avg_steps_success") for c in cs]
    mean = sum(rates) / len(rates)
    return {"rate": mean, "k": None, "n": cs[0]["n"], "runs": cs, "min": min(rates), "max": max(rates),
            "ci95": [min(rates), max(rates)],  # chart whiskers for multi-run rows = min-max over runs
            "avg_steps_success": (sum(steps) / len(steps)) if all(v is not None for v in steps) else None}


def row_has_data(agg: dict, key) -> bool:
    if isinstance(key, dict):  # a row config
        return any(row_cell(agg, key, t, c) for t in ("lift", "stack", "sort")
                   for c in ("nominal", "real_perturb", "hard_perturb"))
    return any(agg["cells"].get(key, {}).get(t) for t in agg["cells"].get(key, {}))


def visible_methods(content: dict, agg: dict, keep_empty_optional: bool = False) -> list[dict]:
    """Main-table rows to show: optional rows without any data are dropped."""
    out = []
    for m in content.get("methods", []):
        if m.get("hidden") or (m.get("optional") and not keep_empty_optional and not row_has_data(agg, m)):
            continue
        out.append(m)
    return out


def fmt_pct(rate: float) -> str:
    v = 100.0 * rate
    return "100" if abs(v - 100.0) < 1e-9 else f"{v:.1f}"


def fmt_cell(c) -> str:
    if c is None:
        return DASH
    if c.get("runs"):
        return fmt_pct(c["rate"])
    return f"{c['k']}/{c['n']}"


def fmt_range(c) -> str:
    """'min-max' over runs in percent for multi-run cells."""
    if c is None or not c.get("runs"):
        return ""
    return f"{100 * c['min']:.0f}\u2013{100 * c['max']:.0f}"


# --------------------------------------------------------------------------- tables
def table_markdown(content: dict, agg: dict, keep_empty_optional: bool = True) -> str:
    tasks = tasks_of(content)
    conds = conditions_of(content)
    lines = [f"# Results table data (generated {agg['generated']})", "",
             f"results dir: `{agg['results_dir']}`  test seeds: {agg['test_seeds'][0]}-{agg['test_seeds'][1]}", ""]
    hdr = ["Method"] + [f"{tl} {c['short']}" for _, tl in tasks for c in conds]
    for title, rows in (("Main", visible_methods(content, agg, keep_empty_optional)),
                        ("Ablation", content.get("ablations", []))):
        lines += [f"## {title}", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for r in rows:
            vals = [fmt_cell(row_cell(agg, r, t, c["key"])) for t, _ in tasks for c in conds]
            lines.append(f"| {r['label']} (`{r['key']}`) | " + " | ".join(vals) + " |")
        lines.append("")
    lines += ["## Diagnostics", ""]
    lines += [f"- skipped {s['source']}: {s['reason']}" for s in agg["skipped"]] or ["- no skipped records"]
    lines += [f"- UNMATCHED method {m!r} in {', '.join(srcs)} (add it to an 'aliases' list in content.json)"
              for m, srcs in agg["unmatched_methods"].items()]
    lines += [f"- DUPLICATE {d['cell']}: {d['sources']} {d['k_n']}" for d in agg["duplicates"]]
    lines += [f"- note {n}" for n in agg["notes"]]
    lines += [f"- ignored non-test records: {f} ({n})" for f, n in sorted(agg.get("non_test_records", {}).items())]
    return "\n".join(lines) + "\n"


def write_table_data(content: dict, agg: dict, out_dir) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "results_table.json"
    with open(js, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=1)
    mdp = out_dir / "results_table.md"
    mdp.write_text(table_markdown(content, agg), encoding="utf-8")
    return js, mdp


# --------------------------------------------------------------------------- chart
def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt


def chart_methods(content: dict, agg: dict, keep_empty_optional: bool = False) -> list[dict]:
    return [m for m in visible_methods(content, agg, keep_empty_optional) if m.get("in_chart", True)]


def fmt_steps(c) -> str:
    return DASH if c is None or c.get("avg_steps_success") is None else f"{c['avg_steps_success']:.0f}"


def draw_chart(content: dict, agg: dict, out_base, width_pt: float = 396.0, height_pt: float = 130.0,
               keep_empty_optional: bool = False, formats=("pdf", "png"), dpi: int = 400) -> list[Path]:
    """Grouped columns with Wilson 95% CIs. chart.facet = "task" (default): one panel per task, bar groups =
    conditions; "condition": one panel per condition, bar groups = tasks. One bar per method."""
    plt = _setup_matplotlib()
    from matplotlib.patches import Patch

    cfg = content.get("chart", {})
    tasks = tasks_of(content)
    conds = [c for c in conditions_of(content) if c["key"] in cfg.get("conditions", [c["key"]])]  # subset shown
    methods = chart_methods(content, agg, keep_empty_optional)
    m = max(1, len(methods))
    any_data = any(row_cell(agg, mm, t, c["key"]) for mm in methods for t, _ in tasks for c in conds)
    by_task = cfg.get("facet", "task") == "task"
    panels = [(t, tl) for t, tl in tasks] if by_task else [(c["key"], c.get("long", c["key"])) for c in conds]
    groups = [(c["key"], c.get("short", c["key"])) for c in conds] if by_task else [(t, tl) for t, tl in tasks]

    fig = plt.figure(figsize=(width_pt / 72.0, height_pt / 72.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=1.5 / 72, wspace=0.02, hspace=0.0)
    axes = fig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    group_w = float(cfg.get("group_width", 0.8))
    slot = group_w / m
    bar_w = slot * float(cfg.get("bar_fill", 0.86))  # leftover = surface gap between touching bars

    for ax, (pkey, plabel) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5, linestyle="-")
        ax.xaxis.grid(False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="both", length=0, pad=2)
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([gl for _, gl in groups], color=INK)
        ax.set_title(plabel, color=INK, pad=3)
        for g, (gkey, _) in enumerate(groups):
            task, cond = (pkey, gkey) if by_task else (gkey, pkey)
            for i, mm in enumerate(methods):
                x = g + (i - (m - 1) / 2.0) * slot
                c = row_cell(agg, mm, task, cond)
                if c is None:
                    if any_data:
                        ax.text(x, 1.0, DASH, ha="center", va="bottom", fontsize=6, color=INK2)
                    continue
                h = 100.0 * c["rate"]
                lo, hi = 100.0 * c["ci95"][0], 100.0 * c["ci95"][1]
                ax.bar(x, h, width=bar_w, color=mm.get("color", "#257de0"), linewidth=0, zorder=2)
                ax.errorbar(x, h, yerr=[[max(0.0, h - lo)], [max(0.0, hi - h)]], fmt="none", ecolor=INK,
                            elinewidth=0.5, capsize=1.0, capthick=0.5, zorder=3)
        if not any_data:
            ax.text(0.5, 0.5, cfg.get("empty_text", "results pending"), transform=ax.transAxes,
                    ha="center", va="center", fontsize=7.5, color=INK2, style="italic")
    axes[0].set_ylabel(cfg.get("ylabel", "Success rate (%)"))

    handles = [Patch(facecolor=mm.get("color", "#257de0"), linewidth=0) for mm in methods]
    labels = [mm.get("legend", mm["label"]) for mm in methods]
    n = len(methods)
    # one legend row if possible (shrinking type/spacing a little first), else row-major rows
    for nrows, fsize, colsp in [(1, 7.0, 1.1), (1, 6.5, 0.8)] + [(r, 7.0, 1.1) for r in range(2, n + 1)]:
        ncol = max(1, math.ceil(n / nrows))
        order = [i for c in range(ncol) for i in range(c, n, ncol)]  # matplotlib fills column-major
        leg = fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center",
                         ncol=ncol, frameon=False, fontsize=fsize, handlelength=0.9, handleheight=0.9,
                         handletextpad=0.4, columnspacing=colsp, borderaxespad=0.0, labelcolor=INK)
        fig.canvas.draw()
        if ncol <= 1 or leg.get_window_extent().width <= fig.bbox.width * 0.995:
            break
        leg.remove()

    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_base.with_suffix("." + fmt)
        fig.savefig(p, dpi=dpi, metadata={"Creator": "make_figures.py"} if fmt == "pdf" else None)
        paths.append(p)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--content", default=str(DEFAULT_CONTENT))
    ap.add_argument("--results-dir", default=None, help="default: paths.results_dir in content.json")
    ap.add_argument("--out-dir", default=None, help="default: paths.build_dir in content.json")
    ap.add_argument("--width", type=float, default=396.0, help="chart width in pt")
    ap.add_argument("--height", type=float, default=130.0, help="chart height in pt")
    ap.add_argument("--allow-missing-seeds", action="store_true",
                    help="accept records without a 'seeds' field (otherwise skipped)")
    ap.add_argument("--keep-empty-optional", action="store_true",
                    help="keep optional rows (e.g. residual) even without data")
    a = ap.parse_args(argv)
    content_path = Path(a.content).resolve()
    content = load_content(content_path)
    base = content_path.parent
    paths = content.get("paths", {})
    results_dir = resolve_path(a.results_dir or paths.get("results_dir", "../results"), base)
    out_dir = resolve_path(a.out_dir or paths.get("build_dir", "build"), base)
    agg = aggregate(content, results_dir, allow_missing_seeds=a.allow_missing_seeds)
    check_duplicates(agg)
    js, mdp = write_table_data(content, agg, out_dir)
    charts = draw_chart(content, agg, out_dir / "success_rates", a.width, a.height, a.keep_empty_optional)
    sys.stdout.write(table_markdown(content, agg))
    print(f"wrote {js}\nwrote {mdp}\n" + "\n".join(f"wrote {p}" for p in charts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
