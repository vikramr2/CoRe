"""Convert an analysis summary.md (headings, paragraphs, pipe tables) to LaTeX for the hypothesis notes.
python figs/md2tex.py IN.md OUT.tex [heading level offset]"""
import re
import sys

UNI = {"±": r"$\pm$", "×": r"$\times$", "Δ": r"$\Delta$", "–": "--", "→": r"$\to$", "−": "-", "°": r"$^\circ$",
       "θ": r"$\theta$", "β": r"$\beta$", "λ": r"$\lambda$", "≥": r"$\geq$", "≤": r"$\leq$"}
LEVELS = ["section*", "subsection*", "subsubsection*", "paragraph*"]


def esc(s):
    out = []
    code = False
    for part in re.split(r"(`[^`]*`)", s):
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(r"\texttt{" + esc_plain(part[1:-1]) + "}")
            code = True
        else:
            out.append(esc_plain(part))
    del code
    t = "".join(out)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    return t


def esc_plain(s):
    s = s.replace("\\|", "|")
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("^", r"\^{}"), ("~", r"\~{}"), ("<", r"$<$"), (">", r"$>$")):
        s = s.replace(a, b)
    for a, b in UNI.items():
        s = s.replace(a, b)
    s = s.replace("|", r"$|$")
    return s


def split_row(line):
    line = line.strip().strip("|")
    cells, cur, i = [], "", 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += "\\|"
            i += 2
            continue
        if line[i] == "|":
            cells.append(cur.strip())
            cur = ""
        else:
            cur += line[i]
        i += 1
    cells.append(cur.strip())
    return cells


def brk(t):
    """Allow line breaks after underscores and hyphens inside narrow table cells."""
    return t.replace(r"\_", r"\_\allowbreak{}").replace("-", r"-\allowbreak{}").replace("/", r"/\allowbreak{}")


def table(rows):
    head, body = rows[0], [r for r in rows[2:]]
    n = len(head)
    size = r"\tiny" if n > 10 else (r"\scriptsize" if n > 6 else r"\footnotesize")
    w = f"{0.98 / n:.4f}\\linewidth-2\\tabcolsep"
    spec = "".join(r">{\raggedright\arraybackslash}p{\dimexpr " + w + "}" for _ in range(n)) if n > 4 else "l" * n
    out = [r"{" + size + r"\setlength{\tabcolsep}{2.5pt}", r"\begin{longtable}{" + spec + "}", r"\toprule",
           " & ".join(r"\textbf{" + brk(esc(h)) + "}" for h in head) + r" \\", r"\midrule", r"\endhead"]
    for r in body:
        r = (r + [""] * n)[:n]
        out.append(" & ".join(brk(esc(c)) for c in r) + r" \\")
    out += [r"\bottomrule", r"\end{longtable}}"]
    return "\n".join(out)


def convert(md, off=1):
    out, para, tab = [], [], []

    def flush():
        if para:
            out.append(esc(" ".join(para)) + "\n")
            para.clear()
        if tab:
            out.append(table(tab))
            tab.clear()
    for line in md.splitlines():
        if line.startswith("|"):
            if para:
                out.append(esc(" ".join(para)) + "\n")
                para.clear()
            tab.append(split_row(line))
            continue
        if tab:
            flush()
        m = re.match(r"(#+)\s+(.*)", line)
        if m:
            flush()
            lvl = min(len(m.group(1)) - 1 + off, len(LEVELS) - 1)
            out.append("\\" + LEVELS[lvl] + "{" + esc(m.group(2)) + "}")
        elif not line.strip():
            flush()
        elif line.lstrip().startswith(("- ", "* ")):
            flush()
            out.append(r"\noindent$\bullet$ " + esc(line.lstrip()[2:]) + r"\par")
        else:
            para.append(line.strip())
    flush()
    return "\n".join(out)


if __name__ == "__main__":
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    md = open(sys.argv[1]).read()
    md = "\n".join(md.splitlines()[1:])  # drop the file's own title
    open(sys.argv[2], "w").write(convert(md, off))
