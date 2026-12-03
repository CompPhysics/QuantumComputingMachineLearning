#!/usr/bin/env python3
"""Generate the Jupyter notebook of a teaching week from its Beamer slides.

    python3 beamer_to_notebook.py week1              # writes week1/week1.ipynb
    python3 beamer_to_notebook.py week1 --execute    # ... and runs it (jupyter nbconvert)
    python3 beamer_to_notebook.py --all --execute    # every weekN/weekN.tex that exists

The slides weekN/weekN.tex are the source; the notebook is never edited by
hand.  Sections become '##' headings, frames '###' headings, the text of the
frames Markdown with MathJax, and every Python listing a code cell, in the
order of the slides, so that the notebook runs from top to bottom and holds
the same code as the slides.

Conventions of the slides that this converter relies on

* one frame = \\begin{frame}[options]{Title} ... \\end{frame}, sections with \\section{}
* code in lstlisting environments (Python).  A listing that starts with the
  comment line '# not executed' is shown as text and not run (as shell
  commands when that line contains the word 'terminal')
* a line '% notebook: skip' inside a frame leaves that frame out of the notebook
* circuits (quantikz) and tikzpicture drawings are rendered to
  weekN/figures/weekN-drawingK.png with pdflatex and pdftoppm; without these
  programs the notebook refers to the slides instead
* figures are included from the week folder: \\includegraphics{figures/name.png}

Requires Python 3.9+ and nbformat (pip install nbformat); execution requires
jupyter with nbconvert.
"""
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent

MATH_MACROS = [(r"\bm{", r"\boldsymbol{"), (r"\Hilbert", r"\mathcal{H}")]


# ----------------------------------------------------------------------------
# small parsing helpers
# ----------------------------------------------------------------------------
def braced(text, start):
    """Return (content, index after the closing brace) of the group opening at start."""
    assert text[start] == "{", text[start:start + 20]
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "{" and (k == 0 or text[k - 1] != "\\"):
            depth += 1
        elif text[k] == "}" and text[k - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:k], k + 1
    raise ValueError("unbalanced braces: " + text[start:start + 60])


def replace_command(text, name, func, nargs=1):
    """Replace every \\name{a}{b}.. by func(a, b, ..), with balanced braces."""
    out, pos = [], 0
    pattern = re.compile(r"\\" + name + r"(?:\[[^\]]*\])?\{")
    while True:
        m = pattern.search(text, pos)
        if not m:
            out.append(text[pos:])
            return "".join(out)
        out.append(text[pos:m.start()])
        args, k = [], m.end() - 1
        for _ in range(nargs):
            while text[k] in " \n":
                k += 1
            arg, k = braced(text, k)
            args.append(arg)
        out.append(func(*args))
        pos = k


# ----------------------------------------------------------------------------
# LaTeX of a frame -> Markdown
# ----------------------------------------------------------------------------
def math_fix(m):
    for old, new in MATH_MACROS:
        m = m.replace(old, new)
    return m


def protect_math(text, store):
    """Replace all mathematics by placeholders and keep it in store."""
    def keep(m, display):
        store.append(("\n\n$$\n" + math_fix(m.strip()) + "\n$$\n\n") if display else "$" + math_fix(m) + "$")
        return "\x00%d\x00" % (len(store) - 1)

    def eqnarray(m):
        body = re.sub(r"&\s*(=|\\approx|\\equiv|\\leq|\\geq|<|>)\s*&", r"&\1", m.group(2))
        body = re.sub(r"\\label\{[^}]*\}|\\nonumber", "", body)
        return keep("\\begin{aligned}" + body + "\\end{aligned}", True)

    text = re.sub(r"\\begin\{(eqnarray|align)\*?\}(.*?)\\end\{\1\*?\}", eqnarray, text, flags=re.S)
    text = re.sub(r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}",
                  lambda m: keep(re.sub(r"\\label\{[^}]*\}", "", m.group(1)), True), text, flags=re.S)
    text = re.sub(r"\\\[(.*?)\\\]", lambda m: keep(m.group(1), True), text, flags=re.S)
    text = re.sub(r"\$\$(.*?)\$\$", lambda m: keep(m.group(1), True), text, flags=re.S)
    text = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", lambda m: keep(m.group(1), False), text, flags=re.S)
    return text


def restore_math(text, store):
    return re.sub("\x00(\\d+)\x00", lambda m: store[int(m.group(1))], text)


def tabular_to_markdown(m):
    rows = [r.strip() for r in re.split(r"\\\\", m.group(1))]
    rows = [re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", r).strip() for r in rows]
    rows = [[c.strip() for c in r.split("&")] for r in rows if r]
    out = ["", "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out) + "\n"


def lists_to_markdown(text):
    out, stack = [], []
    for line in text.split("\n"):
        s = line.strip()
        m = re.match(r"\\begin\{(itemize|enumerate)\}(\[[^\]]*\])?", s)
        if m:
            stack.append(m.group(1))
            if len(stack) == 1:
                out.append("")
            continue
        if re.match(r"\\end\{(itemize|enumerate)\}", s):
            stack.pop()
            if not stack:
                out.append("")
            continue
        if not stack:
            out.append(line)
            continue
        indent = "   " * (len(stack) - 1)
        if s.startswith("\\item"):
            mark = "1. " if stack[-1] == "enumerate" else "- "
            out.append(indent + mark + s[len("\\item"):].strip())
        elif s:
            out.append(indent + "   " + s)
    return "\n".join(out)


def tex_to_markdown(text):
    store = []
    text = re.sub(r"(?<!\\)%.*", "", text)                      # comments
    text = protect_math(text, store)

    def keep_url(u):
        store.append(u)
        return "\x00%d\x00" % (len(store) - 1)

    text = replace_command(text, "href", lambda u, t: "[%s](%s)" % (t, keep_url(u)), nargs=2)
    text = replace_command(text, "url", lambda u: keep_url("<%s>" % u))
    for old, new in (("---", "—"), ("--", "–"), ("``", "“"), ("''", "”"), ("~", " ")):
        text = text.replace(old, new)
    text = re.sub(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tabular_to_markdown, text, flags=re.S)
    text = replace_command(text, "includegraphics", lambda f: "\n\n![](%s)\n\n" % f)
    text = re.sub(r"\\begin\{(?:block|alertblock|exampleblock)\}\{\}", "\n", text)
    text = replace_command(text, "begin\\{(?:block|alertblock|exampleblock)\\}",
                           lambda t: "\n\n**%s**\n\n" % t.strip().rstrip(":.") if t.strip() else "\n")
    text = re.sub(r"\\end\{(?:block|alertblock|exampleblock)\}", "\n", text)
    text = re.sub(r"\\(?:begin|end)\{(?:center|columns|column|figure)\}(\[[^\]]*\])?(\{[^}]*\})?", "", text)
    text = re.sub(r"\\column\{[^}]*\}", "", text)
    text = re.sub(r"\\(?:vspace|hspace|vskip)\*?\{[^}]*\}|\\(?:pause|centering|small|footnotesize|scriptsize|"
                  r"normalsize|medskip|bigskip|smallskip|noindent|itemsep\s*[\d.]+\w+)\b", "", text)
    text = lists_to_markdown(text)
    text = replace_command(text, "texttt", lambda t: "`%s`" % t.replace("\\_", "_").replace("\\#", "#"))
    for name in ("textbf", "alert"):
        text = replace_command(text, name, lambda t: "**%s**" % t.strip())
    text = replace_command(text, "emph", lambda t: "*%s*" % t.strip())
    text = replace_command(text, "textit", lambda t: "*%s*" % t.strip())
    text = text.replace("\\\\", "  \n")
    for old, new in (("\\&", "&"), ("\\%", "%"), ("\\#", "#"), ("\\_", "_"), ("\\,", " "), ("\\ ", " "),
                     ("\\dots", "…"), ("\\ldots", "…")):
        text = text.replace(old, new)
    text = restore_math(text, store)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ----------------------------------------------------------------------------
# drawings (quantikz, tikzpicture) -> PNG
# ----------------------------------------------------------------------------
def render_drawing(source, preamble, target):
    """Compile one drawing with the preamble of the slides and convert it to PNG."""
    if not (shutil.which("pdflatex") and shutil.which("pdftoppm")):
        return False
    packages = "\n".join(l for l in preamble.split("\n")
                         if re.match(r"\\(usepackage|usetikzlibrary|newcommand|colorlet)", l) and "hyperref" not in l
                         and "listings" not in l)
    doc = ("\\documentclass[border=4pt]{standalone}\n" + packages +
           "\n\\begin{document}\n" + source + "\n\\end{document}\n")
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp) / "d.tex").write_text(doc)
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "d.tex"], cwd=tmp, capture_output=True)
        if run.returncode != 0 or not (pathlib.Path(tmp) / "d.pdf").exists():
            return False
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", "d.pdf", "d"], cwd=tmp, check=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(pathlib.Path(tmp) / "d.png", target)
    return True


# ----------------------------------------------------------------------------
# the notebook
# ----------------------------------------------------------------------------
def convert(week):
    import nbformat
    from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

    folder = HERE / week
    tex = (folder / f"{week}.tex").read_text(encoding="utf-8")
    preamble, body = tex.split("\\begin{document}", 1)
    body = body.split("\\end{document}")[0]

    def meta(name):
        m = re.search(r"\\" + name + r"(?:\[[^\]]*\])?\{", preamble)
        return braced(preamble, m.end() - 1)[0] if m else ""

    cells, pending, drawings = [], [], 0

    def flush():
        if pending:
            cells.append(new_markdown_cell("\n\n".join(pending)))
            pending.clear()

    pending.append("# %s\n\n**%s**  \n%s, %s. %s.\n\n" % (
        tex_to_markdown(meta("title")), tex_to_markdown(meta("subtitle")), tex_to_markdown(meta("author")),
        tex_to_markdown(meta("institute").replace("\\\\", ", ")), tex_to_markdown(meta("date"))) +
        "This notebook follows the slides `%s.pdf` section by section and contains the same code. It is "
        "generated from `%s.tex` with `beamer_to_notebook.py`: change the slides and regenerate, do not edit "
        "the notebook." % (week, week))

    token = re.compile(r"\\section\{|\\begin\{frame\}")
    pos = 0
    while True:
        m = token.search(body, pos)
        if not m:
            break
        if m.group(0).startswith("\\section"):
            name, pos = braced(body, m.end() - 1)
            pending.append("## " + tex_to_markdown(name))
            continue
        end = body.index("\\end{frame}", m.end())
        frame, pos = body[m.end():end], end + len("\\end{frame}")
        opt = re.match(r"\s*\[[^\]]*\]", frame)
        if opt:
            frame = frame[opt.end():]
        title = ""
        if frame.lstrip().startswith("{"):
            k = frame.index("{")
            title, k = braced(frame, k)
            frame = frame[k:]
        if "\\titlepage" in frame or "\\tableofcontents" in frame or "% notebook: skip" in frame:
            continue
        # drawings
        def drawing(match):
            nonlocal drawings
            drawings += 1
            target = folder / "figures" / f"{week}-drawing{drawings}.png"
            if render_drawing(match.group(0), preamble, target):
                return "\\includegraphics{figures/%s}" % target.name
            return "\\emph{(The drawing of this frame is shown on the slides.)}"
        frame = re.sub(r"\\begin\{(quantikz|tikzpicture)\}.*?\\end\{\1\}", drawing, frame, flags=re.S)
        heading = "### " + tex_to_markdown(title) if title else ""
        parts = re.split(r"\\begin\{lstlisting\}(?:\[[^\]]*\])?\n(.*?)\\end\{lstlisting\}", frame, flags=re.S)
        first = True
        for k, part in enumerate(parts):
            if k % 2 == 0:
                text = tex_to_markdown(part)
                if first and heading:
                    text = heading + ("\n\n" + text if text else "")
                    first = False
                if text:
                    pending.append(text)
            elif part.lstrip().startswith("# not executed"):
                language = "bash" if "terminal" in part.lstrip().split("\n")[0] else "python"
                pending.append("```" + language + "\n" + part.rstrip() + "\n```")
            else:
                flush()
                cells.append(new_code_cell(part.rstrip()))
    flush()
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    path = folder / f"{week}.ipynb"
    nbformat.write(nb, path)
    ncode = sum(c.cell_type == "code" for c in cells)
    print(f"{path.relative_to(HERE)}: {len(cells) - ncode} markdown and {ncode} code cells, {drawings} drawings")
    return path


def execute(path):
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=600", path.name], cwd=path.parent, check=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--all" in sys.argv:
        args = sorted((p.parent.name for p in HERE.glob("week*/week*.tex")), key=lambda w: int(w[4:]))
    if not args:
        sys.exit(__doc__)
    for week in args:
        notebook = convert(week)
        if "--execute" in sys.argv:
            execute(notebook)
