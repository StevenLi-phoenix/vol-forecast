"""Convert the Claude Doc HTML export to report.tex verbatim (text untouched)."""
import re, subprocess, sys, html as H

src, out = sys.argv[1], sys.argv[2]
h = open(src, encoding="utf-8").read()

# 1. footnote bodies
notes = {}
def grab(m):
    notes[m.group(1)] = m.group(2)
    return ""
h = re.sub(r'<p data-footnote="(\d+)">(.*?)</p>\s*', grab, h, flags=re.S)
order = []
def mark(m):
    fid = m.group(1)
    order.append(fid)
    return f"FNMARK{fid}X"
h = re.sub(r'<span data-atom="footnote" data-footnote="(\d+)"></span>', mark, h)
print("footnotes", len(notes), "marks", len(order), file=sys.stderr)

# 1a. footnote wording changes requested by the user
NOTE_EDITS = [
    ("Approval for tree ensembles has been requested.",
     "Tree ensembles are not among the course approaches and may not be approved."),
]
for a, b in NOTE_EDITS:
    hits = [k for k, v in notes.items() if a in v]
    assert len(hits) == 1, a
    notes[hits[0]] = notes[hits[0]].replace(a, b)

# 1b. explicit figure/table numbers (user request): references rewritten to the sequential numbers
REFS = [
    ("(Figure 3)", "(Figure 7)"),
    ("(Z1–Z5 in the table above)", "(Z1–Z5 in Table 2)"),
    ("(Figure 4)", "(Figure 8)"),
    ("(Figure 5)", "(Figure 18)"),
    ("(Figure 6)", "(Figure 21)"),
    ("(parameters in the figure below)", "(parameters in Figure 22)"),
    ("Table 2 gives the best configuration", "Table 3 gives the best configuration"),
    ("Validation curves are in Figures 4–6.", "Validation curves are in Figures 8–15 and 21."),
    ("across VIX quintiles (figure below)", "across VIX quintiles (Figure 24)"),
]
for a, b in REFS:
    pat = "[ \\u00a0]".join(re.escape(w) for w in a.split(" "))
    h, cnt = re.subn(pat, lambda m: b, h)
    assert cnt == 1, (a, cnt)
tn = [0]
trows = []
def tcap(m):
    tn[0] += 1
    trows.append(len(re.findall(r"<tr>", h[m.end():h.find("</table>", m.end())])))
    return f"<p><strong>Table {tn[0]}.</strong> {m.group(1)}</p>{m.group(2)}"
h = re.sub(r"<p>(<em>(?:(?!</p>).)*?</em>)</p>(\s*<table>)", tcap, h, flags=re.S)
print("tables", tn[0], file=sys.stderr)

# 2. display equations
eqs = []
def eq(m):
    eqs.append(H.unescape(m.group(1)))
    return f"<p>EQNMARK{len(eqs)-1}X</p>"
h = re.sub(r'<pre><code class="language-latex">(.*?)</code></pre>', eq, h, flags=re.S)
print("equations", len(eqs), file=sys.stderr)

# 3. images, in document order
import os
FONT = os.environ.get("VF_FONTSIZE", "10pt"); MARGIN = os.environ.get("VF_MARGIN", "0.6in")
PAIRW = os.environ.get("VF_PAIRH", "2.2in"); SINGH = os.environ.get("VF_SINGH", "2.8in")
SINGW = os.environ.get("VF_SINGW", "0.8")
FLOATPOS = os.environ.get("VF_FLOAT", "!htbp")
figs = []
def fig(m):
    k = len(figs) + 1
    figs.append((f"doc_figures/fig{k:02d}.png", f"<strong>Figure {k}.</strong> " + m.group(1)))
    return f"<p>FIGMARK{len(figs)-1}X</p>"
h = re.sub(r'<p><img src="blob/[^"]+"[^>]*></p>\s*<p>(<em>.*?)</p>', fig, h, flags=re.S)
print("images", len(figs), file=sys.stderr)
# place Figure 1 under the Dataset paragraph so it lands on page 1
_m = re.search(r"<p>FIGMARK0X</p>\s*", h); h = h[:_m.start()] + h[_m.end():]
_c = re.search(r"<strong>Dataset\.</strong>", h); assert _c  # Figure 1 goes right under the Dataset paragraph
_i = h.find("</p>", _c.end()) + len("</p>")
h = h[:_i] + "<p>FIGMARK0X</p>" + h[_i:]

# 4. column widths for tables with long text (keeps them inside the margins)
def strip(s):
    return H.unescape(re.sub(r"<[^>]+>", "", s))
def widths(m):
    t = m.group(0)
    rows = re.findall(r"<tr>(.*?)</tr>", t, flags=re.S)
    cells = [[strip(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, flags=re.S)] for r in rows]
    ncol = max(len(r) for r in cells)
    longest = [max(len(r[i]) for r in cells if i < len(r)) for i in range(ncol)]
    if max(longest) <= 45:
        return t
    w = [min(max(L, 4), 60) for L in longest]
    tot = sum(w)
    cols = "".join(f'<col style="width: {100*x/tot:.1f}%">' for x in w)
    return t.replace("<table>", f"<table><colgroup>{cols}</colgroup>", 1)
h = re.sub(r"<table>.*?</table>", widths, h, flags=re.S)

pass

def pandoc(s, standalone=False):
    args = ["pandoc", "-f", "html", "-t", "latex", "--wrap=preserve"]
    if standalone:
        args += ["-s",
                 "-V", f"geometry:margin={MARGIN}", "-V", f"fontsize={FONT}",
                 "-V", "mainfont=Times New Roman", "-V", "monofont=Menlo",
                 "-V", "mathfont=STIX Two Math", "-V", "colorlinks=true",
                 "-V", "documentclass=article",
                 "-H", os.path.join(os.path.dirname(os.path.abspath(__file__)), "header.tex")]
    return subprocess.run(args, input=s, capture_output=True, text=True, check=True).stdout

tex = pandoc(h, standalone=True)

for fid, body in notes.items():
    fn = pandoc(f"<p>{body}</p>").strip()
    tex = tex.replace(f"FNMARK{fid}X", "\\footnote{" + fn + "}")
for i, e in enumerate(eqs):
    tex = tex.replace(f"EQNMARK{i}X", "\\[\n" + e + "\n\\]")
assert "FNMARK" not in tex and "EQNMARK" not in tex

# figures: image + its caption paragraph.
# Layout by aspect ratio: wide multi-panel figures (w/h >= WIDE_AR) get the full text width,
# two consecutive mid-width figures sit side by side, the rest stand alone at a taller height cap.
import struct
WIDE_AR = float(os.environ.get("VF_WIDE_AR", "2.5"))
FULLW = os.environ.get("VF_FULLW", "0.98"); FULLH = os.environ.get("VF_FULLH", "2.6in")
def aspect(path):
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path), "rb") as f:
        w, hh = struct.unpack(">II", f.read(24)[16:24])  # PNG IHDR width/height
    return w / hh
ars = [aspect(p) for p, _ in figs]
caps = [pandoc(f"<p>{c}</p>").strip() for _, c in figs]
def one(i, w, hmax):
    return ("\\begin{minipage}[t]{" + w + "\\linewidth}\\centering\n"
            "\\includegraphics[width=\\linewidth,height=" + hmax + ",keepaspectratio]{" + figs[i][0] + "}\\par\\vspace{2pt}\n"
            "{\\small " + caps[i] + "\\par}\n\\end{minipage}")
def chunks(ids):
    k = 0
    while k < len(ids):
        a = ids[k]
        if k + 1 < len(ids) and ars[a] < WIDE_AR and ars[ids[k + 1]] < WIDE_AR:
            yield [a, ids[k + 1]]; k += 2
        else:
            yield [a]; k += 1
def group(m):
    ids = [int(x) for x in re.findall(r"FIGMARK(\d+)X", m.group(0))]
    out = []
    for chunk in chunks(ids):
        if len(chunk) == 2:
            body = one(chunk[0], "0.485", PAIRW) + "\\hfill\n" + one(chunk[1], "0.485", PAIRW)
        elif ars[chunk[0]] >= WIDE_AR:
            body = one(chunk[0], FULLW, FULLH)
        else:
            body = one(chunk[0], SINGW, SINGH)
        print(f"figure group {[c + 1 for c in chunk]} ar={[round(ars[c], 2) for c in chunk]}", file=sys.stderr)
        if FLOATPOS == "none":
            out.append("\\begin{center}\n" + body + "\n\\end{center}")
        else:
            pos = "!hb" if chunk == [0] else FLOATPOS  # Figure 1: never above the title
            out.append("\\begin{figure}[" + pos + "]\\centering\n" + body + "\n\\end{figure}")
    return "\n".join(out)
tex = re.sub(r"FIGMARK\d+X(?:\s*FIGMARK\d+X)*", group, tex)
assert "FIGMARK" not in tex
# first heading = document title
tex = re.sub(r"^\\section\{\\texorpdfstring\{(\\textbf\{Forecasting Weekly Realised Volatility of the US Equity Market\})\}\{[^}]*\}\}\\label\{[^}]*\}$",
             lambda m: "\\begin{center}{\\LARGE " + m.group(1) + "}\\end{center}", tex, count=1, flags=re.M)
assert "\\section{\\texorpdfstring{\\textbf{Forecasting" not in tex

tex = re.sub(r"^(\\section\{\\texorpdfstring\{\\textbf\{Appendix)", lambda m: "\\clearpage\n" + m.group(1), tex, count=1, flags=re.M)
assert "\\clearpage\n\\section{\\texorpdfstring{\\textbf{Appendix" in tex
# inline math the Doc kept as plain text (pandoc prints "r\_d", "RV\_t²" literally): typeset as math
TEX_MATH = [  # (old, new, expected count)
    (r"where r\_d is", r"where $r_d$ is", 1),
    (r"n\_\{t+1\} is the number", r"$n_{t+1}$ is the number", 1),
    (r"(VIX/100)² − RV\_t²", r"$(\text{VIX}/100)^2 - RV_t^2$", 1),
    (r"R²\_oos", r"$R^2_{\mathrm{oos}}$", 2),
    (r"d\_j are the singular", r"$d_j$ are the singular", 1),
    (r"min\texttt{ret\_1w},0:", r"$\min($\texttt{ret\_1w}$, 0)$:", 1),
    (r"n\_trees M", r"\texttt{n\_trees} M", 54),
]
for a, b, n in TEX_MATH:
    assert tex.count(a) == n, (a, tex.count(a))
    tex = tex.replace(a, b)
    print(f"math fix x{n}: {a!r} -> {b!r}", file=sys.stderr)
def need(cap):
    k = int(re.search(r"Table (\d+)", cap).group(1))
    r = trows[k - 1]
    return r + 4 if r <= 20 else 4
tex = re.sub(r"^(\\textbf\{Table \d+\.\})", lambda m: "\\needspace{" + str(need(m.group(1))) + "\\baselineskip}\n" + m.group(1), tex, flags=re.M)
header = "% Generated verbatim from the Claude Doc final report (doc_figures/ = the doc's own images). Build: tectonic report.tex\n"
open(out, "w", encoding="utf-8").write(header + tex)
