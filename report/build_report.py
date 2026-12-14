#!/usr/bin/env python3
"""Build the Track 1 mid-term report PDF (NeurIPS-preprint look) with ReportLab -- no TeX needed.

  /home/qhhu/yushi/proj/.venv/bin/python /home/qhhu/yushi/proj/report/build_report.py --preview

Inputs : content.json (all text, table rows, figure/image paths) and ../results/*.json, which are
         aggregated by make_figures.py (Wilson CIs, method-name matching, test-seed filtering).
Outputs: midterm.pdf, build/ (chart PDF/PNG, results_table.json/.md), preview/page-N.png (--preview).

Layout constants were measured from the previous LaTeX/NeurIPS report (US letter, 5.5 x 9 in text
block, Times 10/11, booktabs rules). Missing numbers render as "-" in tables and "TBD" in text.
"""
from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True  # keep report/ free of __pycache__
import make_figures as mf  # noqa: E402

from reportlab.lib.colors import HexColor, white  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT  # noqa: E402
from reportlab.lib.fonts import addMapping  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import BaseDocTemplate, CondPageBreak, Flowable, Frame, PageTemplate, Paragraph  # noqa: E402

try:
    import pymupdf  # vector chart overlay + previews
except ImportError:  # pragma: no cover
    pymupdf = None

# --------------------------------------------------------------------------- geometry & type
PAGE_W, PAGE_H = 612.0, 792.0          # US letter
LEFT, TEXT_W = 108.0, 396.0            # 1.5 in margins, 5.5 in text width
TOP, TEXT_H = 72.0, 648.0              # 1 in top margin, 9 in text height
TEXPT = 72.0 / 72.27                   # one TeX point in PDF points
FS, LEAD = 10 * TEXPT, 10.91           # \normalsize 10/11
FS_SMALL, LEAD_SMALL = 9 * TEXPT, 10 * TEXPT   # \small 9/10 (captions, tables)
FS_FOOT = 8 * TEXPT                    # "Preprint." notice
FS_SEC, LEAD_SEC = 12 * TEXPT, 14 * TEXPT       # \large bold section headings
FS_TITLE, LEAD_TITLE = 17.28 * TEXPT, 20 * TEXPT  # \LARGE bold title
PARSKIP = 5.5 * TEXPT
SEC_BEFORE, SEC_AFTER = 10.01, 11.11   # gives the measured 28.4 / 23.1 pt baseline gaps
EX = 4.48                              # Times x-height at 10 pt (booktabs separations)
ABOVE_RULE, BELOW_RULE = 0.4 * EX, 0.65 * EX
HEAVY, LIGHT, CMID = 0.8 * TEXPT, 0.5 * TEXPT, 0.5 * TEXPT
CMID_KERN = 0.5 * FS                   # \cmidrule(lr) trim
FLOAT_SEP = 12.0                       # \intextsep
NOTICE_BASELINE = 740.09               # from page top
FOOTER_BASELINE = TOP + TEXT_H + 30.0  # footskip 30 pt
INK = HexColor("#000000")
GREY = HexColor("#666666")
HAIR = HexColor("#c2c2c2")

SERIF, SERIF_B, SERIF_I, SERIF_BI, MONO = "Serif", "Serif-Bold", "Serif-Italic", "Serif-BoldItalic", "Courier"


def register_fonts() -> str:
    """STIX General (Times-metric, embedded, wide Unicode) from matplotlib; fall back to base-14 Times."""
    global SERIF, SERIF_B, SERIF_I, SERIF_BI
    try:
        import matplotlib
        d = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        for name, fn in ((SERIF, "STIXGeneral.ttf"), (SERIF_B, "STIXGeneralBol.ttf"),
                         (SERIF_I, "STIXGeneralItalic.ttf"), (SERIF_BI, "STIXGeneralBolIta.ttf")):
            pdfmetrics.registerFont(TTFont(name, str(d / fn)))
        family = "STIXGeneral (embedded)"
    except Exception as e:  # pragma: no cover
        print(f"[warn] STIX fonts unavailable ({e}); using base-14 Times (fewer Unicode glyphs)")
        SERIF, SERIF_B, SERIF_I, SERIF_BI = "Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic"
        family = "Times (base-14)"
    addMapping(SERIF, 0, 0, SERIF)
    addMapping(SERIF, 1, 0, SERIF_B)
    addMapping(SERIF, 0, 1, SERIF_I)
    addMapping(SERIF, 1, 1, SERIF_BI)
    return family


def _compound_aware_hyphenator():
    """pyphen en_US mangles compounds ("front-only" -> fron-t-on-ly): hyphenate plain words with pyphen and
    let compounds break only at their own hyphens (ReportLab embeddedHyphenation)."""
    import pyphen
    dic = pyphen.Pyphen(lang="en_US")

    def hyphenate(word):
        if "-" in word or "\u2013" in word:
            return iter(())
        return dic.iterate(word)
    return hyphenate


def make_styles() -> dict:
    hy = {}
    try:  # optional hyphenation if pyphen happens to be installed
        hy = dict(hyphenationLang=_compound_aware_hyphenator(), embeddedHyphenation=1)
    except ImportError:
        pass
    body = ParagraphStyle("body", fontName=SERIF, fontSize=FS, leading=LEAD, alignment=TA_JUSTIFY,
                          spaceBefore=0, spaceAfter=PARSKIP, allowWidows=0, allowOrphans=0, **hy)
    return {
        "body": body,
        "section": ParagraphStyle("section", fontName=SERIF_B, fontSize=FS_SEC, leading=LEAD_SEC,
                                  alignment=TA_LEFT, spaceBefore=SEC_BEFORE, spaceAfter=SEC_AFTER,
                                  keepWithNext=0, bulletFontName=SERIF_B, bulletFontSize=FS_SEC,
                                  bulletIndent=0),
        "caption": ParagraphStyle("caption", fontName=SERIF, fontSize=FS_SMALL, leading=LEAD_SMALL,
                                  alignment=TA_JUSTIFY, **hy),
        "cell": ParagraphStyle("cell", fontName=SERIF, fontSize=FS_SMALL, leading=LEAD_SMALL, alignment=TA_LEFT),
    }


# --------------------------------------------------------------------------- text helpers
TEMPLATE_RE = re.compile(r"\{\{\s*([a-z_][a-z_0-9]*)\s*:([^}]*)\}\}")


class Ctx:
    """Everything the flowables need: content, aggregated results, styles, warnings."""

    def __init__(self, content, agg, styles, base, keep_empty_optional=False, build_dir=None):
        self.content, self.agg, self.styles, self.base = content, agg, styles, base
        self.build_dir = Path(build_dir) if build_dir else base
        self.keep_empty_optional = keep_empty_optional
        self.warnings: list[str] = []
        self.tbd = 0
        self.table_no = 0
        self.figure_no = 0


def row_config(ctx: Ctx, key_or_row) -> dict:
    """Row config for a key (a main-method row may be a multi-run mean via "runs"), else a bare row."""
    if isinstance(key_or_row, dict):
        return key_or_row
    for m in list(ctx.content.get("methods", [])) + list(ctx.content.get("extra_methods", [])):
        if m["key"] == key_or_row:
            return m
    return {"key": key_or_row}


def fill_templates(text: str, ctx: Ctx) -> str:
    tasks = [t for t, _ in mf.tasks_of(ctx.content)]

    def cell(key, task, cond):
        return mf.row_cell(ctx.agg, row_config(ctx, key), task, cond)

    def steps(c):
        return None if c is None else c.get("avg_steps_success")

    def miss(fn):
        ctx.tbd += 1
        return mf.DASH if fn == "cell" else "TBD"

    def repl(m):
        fn, args = m.group(1), [a.strip() for a in m.group(2).split(":")]
        if fn == "cfg":  # {{cfg:test_seeds}} -> "100000-100099"
            if args[0] == "test_seeds":
                lo, hi = ctx.content.get("test_seeds", [100000, 100099])
                return f"{lo}\u2013{hi}"
            raise ValueError(f"unknown config template {m.group(0)}")
        if fn in ("cell", "count", "rate", "ci", "n", "steps"):
            if len(args) != 3:
                raise ValueError(f"template {m.group(0)} needs METHOD:TASK:COND")
            c = cell(*args)
            if c is None or (fn == "steps" and steps(c) is None):
                return miss(fn)
            if fn in ("cell", "count"):
                return mf.fmt_cell(c)
            if fn == "rate":
                return f"{100 * c['rate']:.0f}%"
            if fn == "n":
                return str(c["n"])
            if fn == "steps":
                return f"{steps(c):.0f}"
            return f"[{100 * c['ci95'][0]:.0f}, {100 * c['ci95'][1]:.0f}]%"
        if fn == "avg":
            if len(args) != 2:
                raise ValueError(f"template {m.group(0)} needs METHOD:COND")
            cs = [cell(args[0], t, args[1]) for t in tasks]
            if any(c is None for c in cs):
                return miss(fn)
            return f"{100 * sum(c['rate'] for c in cs) / len(cs):.0f}%"
        if fn == "drop":  # per-task loss in percentage points from COND1 to COND2 over all tasks: "10–27"
            if len(args) != 3:
                raise ValueError(f"template {m.group(0)} needs METHOD:COND1:COND2")
            ps = [(cell(args[0], t, args[1]), cell(args[0], t, args[2])) for t in tasks]
            if any(a is None or b is None for a, b in ps):
                return miss(fn)
            d = sorted(round(100 * (a["rate"] - b["rate"])) for a, b in ps)
            return f"{d[0]}" if d[0] == d[-1] else f"{d[0]}\u2013{d[-1]}"
        if fn == "steps3":  # mean steps to success for all tasks: "102/178/353"
            if len(args) != 2:
                raise ValueError(f"template {m.group(0)} needs METHOD:COND")
            st = [steps(cell(args[0], t, args[1])) for t in tasks]
            if any(v is None for v in st):
                return miss(fn)
            return "/".join(f"{v:.0f}" for v in st)
        if fn == "ratio":  # steps-to-success ratio A/B: per task (A:B:TASK:COND) or mean over tasks (A:B:COND)
            if len(args) not in (3, 4):
                raise ValueError(f"template {m.group(0)} needs A:B:COND or A:B:TASK:COND")
            ts = [args[2]] if len(args) == 4 else tasks
            rs = [(steps(cell(args[0], t, args[-1])), steps(cell(args[1], t, args[-1]))) for t in ts]
            if any(a is None or b is None or b <= 0 for a, b in rs):
                return miss(fn)
            return f"{sum(a / b for a, b in rs) / len(rs):.1f}\u00d7"
        raise ValueError(f"unknown template {m.group(0)}")

    return TEMPLATE_RE.sub(repl, text)


def to_markup(text: str) -> str:
    """Mini markup -> ReportLab para markup: **b**, *i*, `code`, ~ (non-breaking space)."""
    codes: list[str] = []

    def keep_code(m):
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    t = re.sub(r"`([^`]+)`", keep_code, text)
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<i>\1</i>", t)
    t = t.replace("~", " ")
    return re.sub(r"\x00(\d+)\x00",
                  lambda m: f'<font face="{MONO}">{html.escape(codes[int(m.group(1))], quote=False)}</font>', t)


def rich(text: str, ctx: Ctx) -> str:
    return to_markup(fill_templates(text, ctx))


def caption_para(label: str, text: str, ctx: Ctx, space_before=0.0, space_after=0.0) -> Paragraph:
    """LaTeX-like caption: centred when it fits on one line, justified otherwise."""
    markup = f"{label}: {rich(text, ctx)}"
    style = ParagraphStyle("cap", parent=ctx.styles["caption"], spaceBefore=space_before, spaceAfter=space_after)
    probe = Paragraph(markup, ParagraphStyle("probe", parent=style, alignment=TA_LEFT))
    probe.wrap(TEXT_W, 1e6)
    if len(probe.blPara.lines) == 1:
        style.alignment = TA_CENTER
    return Paragraph(markup, style)


# --------------------------------------------------------------------------- flowables
class TitleBlock(Flowable):
    """Thick rule, bold title, thin rule, bold author line, date line (offsets from the old report)."""

    def __init__(self, title, authors, subtitle):
        super().__init__()
        self.title, self.authors, self.subtitle = title, authors, subtitle

    def _title_lines(self):
        words, lines, cur = self.title.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if pdfmetrics.stringWidth(trial, SERIF_B, FS_TITLE) <= TEXT_W or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        return lines + ([cur] if cur else [])

    def _author_lines(self, gap=12.45):
        lines, cur, width = [], [], 0.0
        for a in self.authors:
            w = pdfmetrics.stringWidth(a, SERIF_B, FS)
            if cur and width + gap + w > TEXT_W:
                lines.append(cur)
                cur, width = [], 0.0
            width += (gap if cur else 0) + w
            cur.append(a)
        return lines + ([cur] if cur else [])

    def wrap(self, aw, ah):
        self.tl = self._title_lines()
        self.al = self._author_lines()
        self.shift = (len(self.tl) - 1) * LEAD_TITLE + (len(self.al) - 1) * LEAD
        # next flowable is a section heading whose first baseline must land 160.98 pt below the frame top
        self.height = 160.98 + self.shift - FS_SEC - SEC_BEFORE
        return TEXT_W, self.height

    def draw(self):
        c, H = self.canv, self.height
        c.setFillColor(INK)
        c.setStrokeColor(INK)
        c.setLineWidth(4 * TEXPT)
        c.line(0, H - 9.19, TEXT_W, H - 9.19)
        c.setFont(SERIF_B, FS_TITLE)
        for i, line in enumerate(self.tl):
            c.drawCentredString(TEXT_W / 2, H - 41.05 - i * LEAD_TITLE, line)
        t_shift = (len(self.tl) - 1) * LEAD_TITLE
        c.setLineWidth(1 * TEXPT)
        c.line(0, H - 60.44 - t_shift, TEXT_W, H - 60.44 - t_shift)
        c.setFont(SERIF_B, FS)
        y = H - 96.81 - t_shift
        for names in self.al:
            widths = [pdfmetrics.stringWidth(a, SERIF_B, FS) for a in names]
            x = (TEXT_W - (sum(widths) + 12.45 * (len(names) - 1))) / 2
            for a, w in zip(names, widths):
                c.drawString(x, y, a)
                x += w + 12.45
            y -= LEAD
        c.setFont(SERIF, FS)
        c.drawCentredString(TEXT_W / 2, y, self.subtitle)


class BooktabsTable(Flowable):
    """LaTeX tabular + booktabs: \\toprule, \\cmidrule(lr), \\midrule, \\bottomrule, strut-based rows.

    header/body: rows of cells; a cell is markup text or dict(text=..., span=n, align='l'|'c'|'r').
    colspec: 'l' | 'c' | 'r' | 'X' (X = wrapping, left-aligned column that fills `width`).
    cmidrules: (header_row, first_col, last_col) drawn under that header row.
    midrules_before: body row indices preceded by a \\midrule.
    outer: LaTeX outer \\tabcolsep padding (False = @{} ... @{}).
    """

    def __init__(self, header, body, colspec, size="small", tabcolsep=6.0, outer=True, width=None,
                 cmidrules=(), midrules_before=(), space_before=0.0, space_after=0.0):
        super().__init__()
        self.header, self.body, self.colspec = header, body, colspec
        self.fs, self.lead = {"small": (FS_SMALL, LEAD_SMALL), "footnotesize": (FS_FOOT, 9.5 * TEXPT)}.get(
            size, (FS, LEAD))
        self.sep, self.outer, self.fixed_width = tabcolsep, outer, width
        self.cmidrules, self.midrules_before = list(cmidrules), set(midrules_before)
        self.spaceBefore, self.spaceAfter = space_before, space_after
        self.hAlign = "CENTER"

    @staticmethod
    def _cell(c):
        return dict(text=c, span=1, align=None) if isinstance(c, str) else {"span": 1, "align": None, **c}

    def _style(self, align):
        al = {"l": TA_LEFT, "c": TA_CENTER, "r": TA_RIGHT}.get(align, TA_LEFT)
        return ParagraphStyle(f"tc{align}", fontName=SERIF, fontSize=self.fs, leading=self.lead, alignment=al)

    def _natural(self, text):
        p = Paragraph(text, self._style("l"))
        p.wrap(1e5, 1e5)
        return max(p.getActualLineWidths0() or [0.0]) + 0.5  # slack: avoid float-precision rewraps

    def _layout(self, avail):
        n = len(self.colspec)
        rows = [("h", r) for r in self.header] + [("b", r) for r in self.body]
        cells = []
        for kind, r in rows:
            out, col = [], 0
            for c in r:
                c = self._cell(c)
                out.append((col, col + c["span"] - 1, c))
                col += c["span"]
            if col != n:
                raise ValueError(f"table row spans {col} columns, colspec has {n}: {r}")
            cells.append((kind, out))
        sep = self.sep
        target = self.fixed_width or avail
        for _ in range(8):  # shrink \tabcolsep if a natural-width table is too wide
            widths = [0.0] * n
            for _, row in cells:
                for c0, c1, c in row:
                    if c0 == c1 and self.colspec[c0] != "X":
                        widths[c0] = max(widths[c0], self._natural(c["text"]))
            for _, row in cells:  # spanning cells widen their columns if needed
                for c0, c1, c in row:
                    if c0 != c1:
                        need = self._natural(c["text"])
                        have = sum(widths[c0:c1 + 1]) + 2 * sep * (c1 - c0)
                        if need > have:
                            for j in range(c0, c1 + 1):
                                widths[j] += (need - have) / (c1 - c0 + 1)
            pads = 2 * sep * (n - 1) + (2 * sep if self.outer else 0)
            xcols = [j for j, s in enumerate(self.colspec) if s == "X"]
            if xcols:
                free = target - sum(widths) - pads
                for j in xcols:
                    widths[j] = max(30.0, free / len(xcols))
            total = sum(widths) + pads
            if total <= target + 0.01 or xcols or sep <= 2.5:
                break
            sep = max(2.5, sep - 0.5)
        self.eff_sep, self.widths = sep, widths
        x = sep if self.outer else 0.0
        self.colx = []
        for w in widths:
            self.colx.append(x)
            x += w + 2 * sep
        self.width = total
        # rows: paragraphs + heights (LaTeX strut: 0.7/0.3 of the baselineskip)
        ht, dp = 0.7 * self.lead, 0.3 * self.lead
        self.rows = []
        for kind, row in cells:
            paras, nlines = [], 1
            for c0, c1, c in row:
                cw = self.colx[c1] + widths[c1] - self.colx[c0]
                align = c["align"] or {"X": "l"}.get(self.colspec[c0], self.colspec[c0] if c0 == c1 else "c")
                p = Paragraph(c["text"], self._style(align))
                p.wrap(cw, 1e5)
                nlines = max(nlines, len(p.blPara.lines))
                paras.append((c0, c1, p))
            self.rows.append((kind, paras, ht + (nlines - 1) * self.lead + dp))
        # vertical stack: list of ("rule", thickness, segments) / ("row", idx) with y offsets from the top
        y = HEAVY + BELOW_RULE
        self.ops = [("rule", 0.0, HEAVY, [(0.0, self.width)])]
        nh = len(self.header)
        for i, (kind, paras, h) in enumerate(self.rows):
            if kind == "b" and (i - nh) in self.midrules_before and i != nh:
                self.ops.append(("rule", y + ABOVE_RULE, LIGHT, [(0.0, self.width)]))
                y += ABOVE_RULE + LIGHT + BELOW_RULE
            self.ops.append(("row", y, i))
            y += h
            if kind == "h":
                segs = []
                for (r, c0, c1) in self.cmidrules:
                    if r == i:
                        x0 = self.colx[c0] - sep + CMID_KERN
                        x1 = self.colx[c1] + widths[c1] + sep - CMID_KERN
                        segs.append((max(0.0, x0), min(self.width, x1)))
                if segs:
                    self.ops.append(("rule", y + ABOVE_RULE, CMID, segs))
                    y += ABOVE_RULE + CMID + BELOW_RULE
                if i == nh - 1:
                    self.ops.append(("rule", y + ABOVE_RULE, LIGHT, [(0.0, self.width)]))
                    y += ABOVE_RULE + LIGHT + BELOW_RULE
        self.ops.append(("rule", y + ABOVE_RULE, HEAVY, [(0.0, self.width)]))
        self.height = y + ABOVE_RULE + HEAVY

    def wrap(self, aw, ah):
        self._layout(aw)
        return self.width, self.height

    def draw(self):
        c, H = self.canv, self.height
        c.setStrokeColor(INK)
        for op in self.ops:
            if op[0] == "rule":
                _, top, th, segs = op
                c.setLineWidth(th)
                for x0, x1 in segs:
                    c.line(x0, H - top - th / 2, x1, H - top - th / 2)
            else:
                _, top, i = op
                baseline = H - top - 0.7 * self.lead
                for c0, c1, p in self.rows[i][1]:
                    p.drawOn(c, self.colx[c0], baseline - p.height + self.fs)


class FigureBlock(Flowable):
    """Camera images (or 'pending' placeholders) plus the success-rate chart."""

    def __init__(self, fig_cfg, chart_png, chart_pdf, overlays, ctx, scale=1.0, caption=None):
        super().__init__()
        self.cfg, self.chart_png, self.chart_pdf = fig_cfg, chart_png, chart_pdf
        self.overlays, self.ctx, self.scale = overlays, ctx, scale
        self.geom = figure_geometry(fig_cfg, scale)
        self.caption = caption  # strip layout: caption paragraph drawn to the right of the images
        if caption is not None:
            cx, _, cw, _ = self.geom["chart"]
            _, ch = caption.wrap(cw, 1e6)
            self.geom["height"] = max(self.geom["height"], ch)
            self.cap_h = ch
        self.width, self.height = self.geom["width"], self.geom["height"]
        self.hAlign = "CENTER"

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        c, H = self.canv, self.height
        for spec, (x, y, w, h) in zip(self.cfg.get("images", []), self.geom["images"]):
            y = H - y - h
            path = mf.resolve_path(spec["path"], self.ctx.base)
            if path.is_file():
                src = prepared_image(path, w, h, self.ctx.build_dir)
                c.drawImage(str(src), x, y, w, h, preserveAspectRatio=True, anchor="c")
                c.setStrokeColor(HAIR)
                c.setLineWidth(0.4)
                c.rect(x, y, w, h, stroke=1, fill=0)
            else:
                c.setFillColor(HexColor("#f4f4f4"))
                c.setStrokeColor(HAIR)
                c.setLineWidth(0.4)
                c.rect(x, y, w, h, stroke=1, fill=1)
                c.setFillColor(GREY)
                c.setFont(SERIF_I, 7)
                c.drawCentredString(x + w / 2, y + h / 2 + 1.5, spec.get("name", "image"))
                c.setFont(SERIF, 6)
                c.drawCentredString(x + w / 2, y + h / 2 - 7, f"TBD: {path.name}")
            tag = spec.get("tag")
            if tag:
                tw = pdfmetrics.stringWidth(tag, SERIF, 7.5)
                c.setFillColor(white)
                c.setStrokeColor(white)
                c.rect(x + 1.5, y + h - 11.0, tw + 3.0, 9.5, stroke=0, fill=1)
                c.setFillColor(INK)
                c.setFont(SERIF, 7.5)
                c.drawString(x + 3.0, y + h - 8.5, tag)
        x, y, w, h = self.geom["chart"]
        if self.caption is not None:  # strip layout: vertically centred caption instead of the chart
            self.caption.drawOn(c, x, H - (H - self.cap_h) / 2 - self.cap_h)
            return
        y = H - y - h
        if self.overlays is not None and self.chart_pdf and Path(self.chart_pdf).is_file():
            ax, ay = c.absolutePosition(x, y)
            self.overlays[id(self)] = (c.getPageNumber() - 1, ax, ay, w, h, str(self.chart_pdf))
        elif self.chart_png and Path(self.chart_png).is_file():
            c.drawImage(ImageReader(str(self.chart_png)), x, y, w, h, preserveAspectRatio=True, anchor="c")


def prepared_image(path: Path, w_pt: float, h_pt: float, build_dir: Path, dpi: int = 450) -> Path:
    """Downscale to ~`dpi` at the printed size and store as high-quality JPEG (keeps the PDF small)."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = min(1.0, (w_pt / 72.0 * dpi) / im.width, (h_pt / 72.0 * dpi) / im.height)
        if scale < 1.0:
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        out = Path(build_dir) / f"fig_{path.stem}.jpg"  # one cache file per image (rebuilt every run)
        im.save(out, quality=92, subsampling=0)
    return out


def figure_geometry(cfg: dict, scale: float = 1.0) -> dict:
    """Boxes (x, y-from-top, w, h) of the images and the chart.

    layout "side": images in a grid with `cols` columns filling `image_block` x text width on the left,
                   chart on the right with the same height (at least `chart_min_height`).
    layout "top" : one row of images across the text width, chart (height `chart_height`) below.
    `scale` < 1 shrinks the figure when the report would exceed max_pages.
    """
    n = len(cfg.get("images", []))
    gap = float(cfg.get("gap", 5))
    aspect = float(cfg.get("image_aspect", 0.75))
    imgs = []
    if cfg.get("layout") == "strip":  # one row of images (each image_width x text width), caption to the right
        w = TEXT_W * float(cfg.get("image_width", 0.15)) * scale
        h = w * aspect
        for i in range(n):
            imgs.append((i * (w + gap), 0.0, w, h))
        cx = n * (w + gap) + float(cfg.get("caption_gap", 6))
        return {"width": TEXT_W, "height": h, "images": imgs, "chart": (cx, 0.0, TEXT_W - cx, h)}
    if cfg.get("layout", "side") == "side":
        cols = max(1, int(cfg.get("cols", 2)))
        rows = -(-n // cols) if n else 0
        block_w = TEXT_W * float(cfg.get("image_block", 0.45)) * scale if n else 0.0
        w = (block_w - (cols - 1) * gap) / cols if n else 0.0
        h = w * aspect
        for i in range(n):
            imgs.append(((i % cols) * (w + gap), (i // cols) * (h + gap), w, h))
        H = max(rows * h + (rows - 1) * gap if n else 0.0, float(cfg.get("chart_min_height", 100)) * scale)
        cx = block_w + float(cfg.get("chart_gap", 6)) if n else 0.0
        return {"width": TEXT_W, "height": H, "images": imgs, "chart": (cx, 0.0, TEXT_W - cx, H)}
    row_w = TEXT_W * scale
    img_w = (row_w - (n - 1) * gap) / n if n else 0.0
    img_h = img_w * aspect
    x0 = (TEXT_W - row_w) / 2
    for i in range(n):
        imgs.append((x0 + i * (img_w + gap), 0.0, img_w, img_h))
    ch = float(cfg.get("chart_height", 112)) * (0.5 + 0.5 * scale)
    top = img_h + gap if n else 0.0
    return {"width": TEXT_W, "height": top + ch, "images": imgs, "chart": (0.0, top, TEXT_W, ch)}


class Float(Flowable):
    """A table or figure with its caption, placed like a LaTeX [htb] float by ReportDoc:
    if it does not fit on the current page it is deferred to the top of the next page while
    the following text keeps filling the current one."""

    def __init__(self, parts, space_before=FLOAT_SEP - PARSKIP, space_after=FLOAT_SEP):
        super().__init__()
        self.parts = parts
        self.spaceBefore, self.spaceAfter = space_before, space_after

    def wrap(self, aw, ah):
        self.sizes, total = [], 0.0
        for i, p in enumerate(self.parts):
            w, h = p.wrap(aw, 1e6)
            sb = p.getSpaceBefore() if i > 0 else 0.0
            sa = p.getSpaceAfter() if i < len(self.parts) - 1 else 0.0
            self.sizes.append((w, h, sb, sa))
            total += sb + h + sa
        self.width, self.height = aw, total
        return aw, total

    def draw(self):
        y = self.height
        for p, (w, h, sb, sa) in zip(self.parts, self.sizes):
            y -= sb + h
            x = (self.width - w) / 2 if getattr(p, "hAlign", "LEFT") == "CENTER" else 0.0
            p.drawOn(self.canv, x, y)
            y -= sa


class FlushFloats(Flowable):
    """Marker: place any still-deferred floats here (end of document)."""

    def wrap(self, aw, ah):
        return 0, 0

    def draw(self):
        pass


class EndMarker(Flowable):
    """Zero-size flowable recording where the text ends (for the 'free space' report)."""

    def __init__(self, sink):
        super().__init__()
        self.sink = sink

    def wrap(self, aw, ah):
        return 0, 0

    def draw(self):
        _, y = self.canv.absolutePosition(0, 0)
        self.sink["page"] = self.canv.getPageNumber()
        self.sink["free_pt"] = y - (PAGE_H - TOP - TEXT_H)


# --------------------------------------------------------------------------- tables from results
def results_table(ctx: Ctx) -> list:
    cfg = ctx.content.get("results_table", {})
    tasks, conds = mf.tasks_of(ctx.content), mf.conditions_of(ctx.content)
    methods = mf.visible_methods(ctx.content, ctx.agg, ctx.keep_empty_optional)
    cols = [(t, c["key"]) for t, _ in tasks for c in conds]
    best = {}
    if cfg.get("bold_best", True):  # best non-privileged value per column (multi-run rows: their mean); ties bold
        for col in cols:
            vals = [(mf.row_cell(ctx.agg, m, *col) or {}).get("rate") for m in methods if not m.get("upper_bound")]
            vals = [v for v in vals if v is not None]
            if len(vals) >= 2:
                best[col] = max(vals)
    header = [[""] + [{"text": tl, "span": len(conds), "align": "c"} for _, tl in tasks],
              ["Method"] + [html.escape(c["short"]) for _ in tasks for c in conds]]
    cmid = [(0, 1 + i * len(conds), (i + 1) * len(conds)) for i in range(len(tasks))]
    small = '<font size="6.6" color="#555555">{}</font>'
    body, mid_before, prev_group = [], [], None
    for r, m in enumerate(methods):
        if m.get("upper_bound") and r > 0 and not any(x.get("upper_bound") for x in methods[:r]):
            mid_before.append(len(body))
        group = m.get("group")
        if group and group != prev_group:  # booktabs-style group heading row, members indented below it
            body.append([{"text": to_markup(group), "span": 1 + len(cols), "align": "l"}])
        prev_group = group
        label = ("\u00a0" * 3 + to_markup(m["sublabel"])) if group and m.get("sublabel") else to_markup(m["label"])
        row = [label]
        cells = [mf.row_cell(ctx.agg, m, *col) for col in cols]
        for col, cell in zip(cols, cells):
            txt = mf.fmt_cell(cell)
            if cell is not None and col in best and abs(cell["rate"] - best[col]) < 1e-9 and not m.get("upper_bound"):
                txt = f"<b>{txt}</b>"
            row.append(txt)
        body.append(row)
        if m.get("runs"):  # second, small line with the min-max over the training runs
            body.append([small.format("\u00a0" * 3 + to_markup(m.get("range_label", "min\u2013max over runs")))]
                        + [small.format(mf.fmt_range(c)) if c is not None else "" for c in cells])
    ctx.table_no += 1
    cap = caption_para(f"Table {ctx.table_no}", cfg.get("caption", ""), ctx, space_after=5.0)
    wrap = cfg.get("wrap_labels", False)  # wrapping method column that fills the text width
    tab = BooktabsTable(header, body, ["X" if wrap else "l"] + ["r"] * len(cols), size=cfg.get("font", "small"),
                        tabcolsep=float(cfg.get("tabcolsep", 6.0)), cmidrules=cmid, midrules_before=mid_before,
                        width=TEXT_W if wrap else None)
    return [Float([cap, tab])]


def ablation_table(ctx: Ctx) -> list:
    cfg = ctx.content.get("ablation_table", {})
    rows_cfg = ctx.content.get("ablations", [])
    if not rows_cfg:
        return []
    task_lbl = dict(mf.tasks_of(ctx.content))
    cond_cfg = {c["key"]: c for c in mf.conditions_of(ctx.content)}
    cols = [tuple(c) for c in cfg.get("columns", [[t, "real_perturb"] for t in task_lbl])]
    if cfg.get("drop_empty_rows"):
        rows_cfg = [r for r in rows_cfg if any(mf.row_cell(ctx.agg, row_config(ctx, r), *col) for col in cols)] \
            or rows_cfg
    conds_used = list(dict.fromkeys(c for _, c in cols))
    if len(conds_used) == 1:  # group header = the condition, sub-headers = tasks
        header = [["", {"text": cond_cfg[conds_used[0]]["long"], "span": len(cols), "align": "c"}],
                  ["Variant"] + [task_lbl[t] for t, _ in cols]]
        cmid = [(0, 1, len(cols))]
    else:  # group by task, sub-headers = condition short names
        groups = []
        for t, c in cols:
            if groups and groups[-1][0] == t:
                groups[-1][1].append(c)
            else:
                groups.append((t, [c]))
        header = [[""] + [{"text": task_lbl[t], "span": len(cs), "align": "c"} for t, cs in groups],
                  ["Variant"] + [html.escape(cond_cfg[c]["short"]) for _, c in cols]]
        cmid, start = [], 1
        for _, cs in groups:
            cmid.append((0, start, start + len(cs) - 1))
            start += len(cs)
    def abl_cell(r, col):
        c = mf.row_cell(ctx.agg, row_config(ctx, r), *col)
        if c is None:
            return mf.DASH
        txt = f"{c['k']}" if cfg.get("cell_format") == "count" and c.get("k") is not None else mf.fmt_cell(c)
        rep = mf.get_cell(ctx.agg, r["rep"], *col) if r.get("rep") else None
        return f"{txt} ({rep['k']})" if rep is not None else txt
    body = [[to_markup(r["label"])] + [abl_cell(r, col) for col in cols] for r in rows_cfg]
    ctx.table_no += 1
    cap = caption_para(f"Table {ctx.table_no}", cfg.get("caption", ""), ctx, space_after=5.0)
    tab = BooktabsTable(header, body, ["l"] + ["r"] * len(cols), size=cfg.get("font", "small"),
                        tabcolsep=float(cfg.get("tabcolsep", 6.0)), cmidrules=cmid,
                        midrules_before=[1] if len(body) > 1 and cfg.get("ref_rule", True) else [])
    return [Float([cap, tab])]


def timeline_table(ctx: Ctx) -> list:
    cfg = ctx.content.get("timeline", {})
    header = [[to_markup(h) for h in cfg.get("header", ["Dates", "Work and deliverable"])]]
    body = [[to_markup(d), rich(w, ctx)] for d, w in cfg.get("rows", [])]
    tab = BooktabsTable(header, body, ["l", "X"], size=cfg.get("font", "small"), tabcolsep=6.0, outer=False,
                        width=TEXT_W, space_before=FLOAT_SEP - PARSKIP - 3.0, space_after=0.0)
    return [tab]


# --------------------------------------------------------------------------- document
class ReportDoc(BaseDocTemplate):
    def __init__(self, filename, meta, **kw):
        super().__init__(filename, pagesize=(PAGE_W, PAGE_H), leftMargin=LEFT,
                         rightMargin=PAGE_W - LEFT - TEXT_W, topMargin=TOP, bottomMargin=PAGE_H - TOP - TEXT_H,
                         title=meta.get("title", ""), author=", ".join(meta.get("authors", [])),
                         subject=meta.get("pdf_subject", ""), creator="build_report.py (ReportLab)", **kw)
        self.meta = meta
        self._deferred: list[Float] = []
        frame = Frame(LEFT, PAGE_H - TOP - TEXT_H, TEXT_W, TEXT_H, leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0, id="body", overlapAttachedSpace=0)
        self.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=self._decorate)])

    def _fits(self, f) -> bool:
        fr = self.frame
        avail = fr._y - fr._y1p - f.getSpaceBefore()
        _, h = f.wrap(fr._getAvailableWidth(), avail)
        return h <= avail + 1e-6

    def _release(self, flowables):
        for f in self._deferred:
            f._forced = True
        flowables[0:0] = self._deferred
        self._deferred = []

    def handle_flowable(self, flowables):
        """LaTeX-like float placement on top of ReportLab's sequential flow."""
        if self._deferred and getattr(self, "frame", None) is not None and self.frame._atTop:
            self._release(flowables)  # deferred floats go to the top of the new page, in order
        f = flowables[0]
        if isinstance(f, FlushFloats):
            del flowables[0]
            self._release(flowables)
            return
        if isinstance(f, Float) and not getattr(f, "_forced", False) and not self.frame._atTop:
            text_follows = any(not isinstance(x, (Float, FlushFloats, EndMarker)) for x in flowables[1:])
            if text_follows and (self._deferred or not self._fits(f)):
                self._deferred.append(flowables.pop(0))
                return
        super().handle_flowable(flowables)

    def _decorate(self, canv, doc):
        canv.saveState()
        if self.meta.get("draft"):  # small grey header so a draft is never mistaken for the final report
            canv.setFillColor(GREY)
            canv.setFont(SERIF_I, FS_FOOT)
            canv.drawRightString(LEFT + TEXT_W, PAGE_H - TOP + 26, self.meta["draft"])
        canv.setFillColor(INK)
        if doc.page == 1 and self.meta.get("notice"):
            canv.setFont(SERIF, FS_FOOT)
            canv.drawString(LEFT, PAGE_H - NOTICE_BASELINE, self.meta["notice"])
        elif doc.page > 1 and self.meta.get("page_numbers", True):
            canv.setFont(SERIF, FS)
            canv.drawCentredString(LEFT + TEXT_W / 2, PAGE_H - FOOTER_BASELINE, str(doc.page))
        canv.restoreState()


def story(ctx: Ctx, chart_png, chart_pdf, overlays, fig_scale, end_sink) -> list:
    meta = ctx.content["meta"]
    st = [TitleBlock(meta["title"], meta.get("authors", []), meta.get("subtitle", ""))]
    for si, sec in enumerate(ctx.content["sections"], start=1):
        # \needspace: heading only if it fits with >= 3 lines of text below (else new page)
        st.append(CondPageBreak(SEC_BEFORE + LEAD_SEC + SEC_AFTER + 3 * LEAD))
        st.append(Paragraph(to_markup(sec["title"]),
                            ParagraphStyle(f"sec{si}", parent=ctx.styles["section"],
                                           leftIndent=pdfmetrics.stringWidth(str(si), SERIF_B, FS_SEC) + FS_SEC),
                            bulletText=str(si)))
        for blk in sec["blocks"]:
            kind = blk["type"]
            if kind == "para":
                st.append(Paragraph(rich(blk["text"], ctx), ctx.styles["body"]))
            elif kind == "results_table":
                st += results_table(ctx)
            elif kind == "ablation_table":
                st += ablation_table(ctx)
            elif kind == "timeline":
                st += timeline_table(ctx)
            elif kind == "figure":
                fcfg = ctx.content.get("figure", {})
                ctx.figure_no += 1
                if fcfg.get("layout") == "strip":
                    cap = Paragraph(f"Figure {ctx.figure_no}: {rich(fcfg.get('caption', ''), ctx)}",
                                    ParagraphStyle("figcap", parent=ctx.styles["caption"], alignment=TA_LEFT))
                    st.append(Float([FigureBlock(fcfg, chart_png, chart_pdf, overlays, ctx, scale=fig_scale,
                                                 caption=cap)]))
                else:
                    fig = FigureBlock(fcfg, chart_png, chart_pdf, overlays, ctx, scale=fig_scale)
                    cap = caption_para(f"Figure {ctx.figure_no}", fcfg.get("caption", ""), ctx, space_before=7.0)
                    st.append(Float([fig, cap]))
            else:
                raise ValueError(f"unknown block type {kind!r}")
    st += [FlushFloats(), EndMarker(end_sink)]
    return st


def overlay_vector_charts(src_pdf: Path, dst_pdf: Path, overlays: dict):
    doc = pymupdf.open(str(src_pdf))
    for pno, x, y, w, h, chart in overlays.values():
        with pymupdf.open(chart) as cdoc:
            rect = pymupdf.Rect(x, PAGE_H - y - h, x + w, PAGE_H - y)
            doc[pno].show_pdf_page(rect, cdoc, 0, keep_proportion=True, overlay=True)
    doc.save(str(dst_pdf), garbage=3, deflate=True)
    doc.close()


def build_once(ctx, out_pdf: Path, build_dir: Path, fig_scale: float, vector: bool):
    fcfg = ctx.content.get("figure", {})
    geom = figure_geometry(fcfg, fig_scale)
    _, _, cw, chh = geom["chart"]
    if fcfg.get("layout") == "strip":  # chart not in the PDF; still written to build/ at a slide-friendly size
        cw, chh = TEXT_W, 130.0
    chart_files = mf.draw_chart(ctx.content, ctx.agg, build_dir / "success_rates", cw, chh,
                                keep_empty_optional=ctx.keep_empty_optional)
    chart_pdf = next(p for p in chart_files if p.suffix == ".pdf")
    chart_png = next(p for p in chart_files if p.suffix == ".png")
    overlays = {} if vector else None
    end = {}
    ctx.table_no = ctx.figure_no = ctx.tbd = 0
    fd, tmp_name = tempfile.mkstemp(suffix=".pdf", dir=str(build_dir))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        doc = ReportDoc(str(tmp), ctx.content["meta"])
        doc.build(story(ctx, chart_png, chart_pdf, overlays, fig_scale, end))
        pages = doc.page
        if vector and overlays:
            overlay_vector_charts(tmp, out_pdf, overlays)
        else:
            shutil.copyfile(tmp, out_pdf)
    finally:
        tmp.unlink(missing_ok=True)
    return pages, end


def render_previews(pdf: Path, out_dir: Path, dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("page-*.png"):
        old.unlink()
    paths = []
    with pymupdf.open(str(pdf)) as doc:
        for i, page in enumerate(doc, start=1):
            p = out_dir / f"page-{i}.png"
            page.get_pixmap(dpi=dpi).save(str(p))
            paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--content", default=str(HERE / "content.json"))
    ap.add_argument("--results-dir", help="override paths.results_dir")
    ap.add_argument("--out", help="override paths.output (PDF path)")
    ap.add_argument("--build-dir", help="override paths.build_dir")
    ap.add_argument("--preview", action="store_true", help="also render page PNGs")
    ap.add_argument("--preview-dir", help="override paths.preview_dir")
    ap.add_argument("--dpi", type=int, default=110, help="preview resolution")
    ap.add_argument("--raster-chart", action="store_true", help="embed the chart as PNG instead of vector PDF")
    ap.add_argument("--keep-empty-optional", action="store_true", help="show optional rows without data")
    ap.add_argument("--allow-missing-seeds", action="store_true", help="accept records lacking 'seeds'")
    ap.add_argument("--draft", default="", help="small grey header text on every page (e.g. 'Interim draft')")
    a = ap.parse_args(argv)

    content_path = Path(a.content).resolve()
    content = mf.load_content(content_path)
    base = content_path.parent
    paths = content.get("paths", {})
    results_dir = mf.resolve_path(a.results_dir or paths.get("results_dir", "../results"), base)
    build_dir = mf.resolve_path(a.build_dir or paths.get("build_dir", "build"), base)
    out_pdf = mf.resolve_path(a.out or paths.get("output", "midterm.pdf"), base)
    preview_dir = mf.resolve_path(a.preview_dir or paths.get("preview_dir", "preview"), base)
    build_dir.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    if a.draft:
        content.setdefault("meta", {})["draft"] = a.draft
    family = register_fonts()
    agg = mf.aggregate(content, results_dir, allow_missing_seeds=a.allow_missing_seeds)
    mf.write_table_data(content, agg, build_dir)
    mf.check_duplicates(agg)
    ctx = Ctx(content, agg, make_styles(), base, keep_empty_optional=a.keep_empty_optional, build_dir=build_dir)
    vector = pymupdf is not None and not a.raster_chart
    max_pages = int(content.get("max_pages", 2))

    scale, pages, end = 1.0, None, {}
    for _ in range(7):  # shrink the figure until the report fits
        pages, end = build_once(ctx, out_pdf, build_dir, scale, vector)
        if pages <= max_pages:
            break
        scale -= 0.05
        print(f"[fit] {pages} pages > {max_pages}; shrinking figure to {scale:.2f}")

    # ------------------------------------------------------------------ report
    n_cells = sum(len(v) for t in agg["cells"].values() for v in t.values())
    print(f"font: {family}; results: {results_dir} ({len(agg['files'])} files, {n_cells} test cells)")
    for s in agg["skipped"]:
        print(f"[skip] {s['source']}: {s['reason']}")
    for m, srcs in agg["unmatched_methods"].items():
        print(f"[UNMATCHED] method {m!r} in {', '.join(srcs)} -> add to an 'aliases' list in content.json")
    for n in agg["notes"]:
        print(f"[note] {n}")
    for spec in content.get("figure", {}).get("images", []):
        p = mf.resolve_path(spec["path"], base)
        if not p.is_file():
            print(f"[missing image] {spec.get('name', '')}: {p}")
    print(f"templates without data (rendered TBD/-): {ctx.tbd}")
    status = "OK" if pages <= max_pages else "TOO LONG"
    print(f"wrote {out_pdf}: {pages} page(s) [{status}, limit {max_pages}], figure scale {scale:.2f}, "
          f"free space after last block on page {end.get('page')}: {end.get('free_pt', 0):.0f} pt "
          f"(~{end.get('free_pt', 0) / LEAD:.0f} body lines)")
    if a.preview:
        if pymupdf is None:
            print("[warn] pymupdf not installed; no previews")
        else:
            for p in render_previews(out_pdf, preview_dir, a.dpi):
                print(f"preview {p}")
    return 0 if pages <= max_pages else 1


if __name__ == "__main__":
    sys.exit(main())
