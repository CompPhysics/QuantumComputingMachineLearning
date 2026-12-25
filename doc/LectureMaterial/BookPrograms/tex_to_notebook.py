r"""Generate the per-chapter Jupyter notebooks of the FYS5419/9419 lecture
notes from the LaTeX chapters (doc/Book/BookFYS5419/chapterN.tex) and the
chapter programs.

    cd doc/Book/BookFYS5419
    python3 BookPrograms/tex_to_notebook.py Notebooks            # all chapters
    python3 BookPrograms/tex_to_notebook.py Notebooks 2,7        # a subset
    python3 BookPrograms/tex_to_notebook.py Notebooks 2 --source 2=chapter2_revised.tex

The converter of the quantum-computing book (doc/Book/BookPrograms/
tex_to_notebook.py, 8 November 2026) with the additions of the copy used by
the quantum-machine-learning book: the root file is bookfys5419.tex
(chapters 1..14 and Appendices A and B, appendix1.tex -> Notebooks/appendixA,
appendix2.tex -> Notebooks/appendixB),
accented names in prose are converted, and a
\multicolumn group heading inside a table row keeps the column count.
The chapter title and abstract are read from the root file (the chapter
files carry no \chapter line), the \be/\ee shorthands are expanded before
parsing, and the output is Notebooks/chapterN/chapterN.ipynb.
"""
import re, json, os, sys, ast, uuid

# An explicit source override lets a reviewed chapter keep its _revised name
# without replacing the author's original chapterN.tex.
SOURCE_OVERRIDES = {}
CLI = None
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", help="Notebook output directory")
    parser.add_argument("chapters", nargs="?", help="Comma-separated chapter keys")
    parser.add_argument("--source", action="append", default=[], metavar="CHAPTER=FILE",
                        help="Use an alternative LaTeX source, e.g. 2=chapter2_revised.tex")
    CLI = parser.parse_args()
    for override in CLI.source:
        key, separator, filename = override.partition("=")
        if not separator or not filename:
            parser.error("--source expects CHAPTER=FILE")
        key = int(key) if key.isdigit() else key
        filename = os.path.abspath(filename)
        if not os.path.isfile(filename):
            parser.error("Source does not exist: " + filename)
        SOURCE_OVERRIDES[key] = filename

# doc/Book, derived from this script's own location (BookPrograms/..) so
# that the script runs unchanged wherever the repository is checked out.
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BOOK_TEX = "bookfys5419.tex"       # the root file with \chapter{} and \abstract{}

CHAPTERS = list(range(1, 15))

# Appendices are named rather than numbered; the second entry is the letter
# used when numbering their equations, tables and figures.
EXTRA = [("appendix1", "A"), ("appendix2", "B")]

# every source the generator knows about, as (key, number) pairs
SOURCES = [(c, c) for c in CHAPTERS] + EXTRA

# BookFigures subdirectory per source, used for TikZ schematics that have no
# \includegraphics and are rendered separately by BookPrograms/render_tikz.py.
DIRS = {c: f"chapter{c}" for c in CHAPTERS}
DIRS["appendix1"] = "appendixA"
DIRS["appendix2"] = "appendixB"

# Listing environments that are shown but not executed (Appendix A): Q# source,
# shell commands, and Python that needs an account with a cloud service.  They
# become fenced code blocks in markdown cells; only Python listings are code cells.
SHOWN = {"QSharp": "text", "Shell": "bash", "PythonShow": "python"}

# Extra lines for the bootstrap cell of a source.  Appendix A runs Qiskit and
# the QDK in one kernel: the objects of the Q# interpreter must be released on
# the thread that created them, and Qiskit's primitives run in worker threads,
# so the automatic garbage collector is switched off (the program cells
# collect explicitly).
EXTRA_BOOTSTRAP = {"appendix1": ("import os, gc, warnings\n"
                                 "os.environ.setdefault('QSHARP_PYTHON_TELEMETRY', 'none')   # no usage telemetry from the QDK\n"
                                 "gc.disable()   # Qiskit's worker threads and the Q# interpreter: collect only in the main thread\n"
                                 "warnings.filterwarnings('ignore')   # deprecation notices of the frameworks\n"),
                   # the program cells of an appendix collect garbage explicitly
                   "appendix2": "import gc\n"}

# shorthands defined in book.tex, expanded before any parsing
SHORTHANDS = [(r"\\be\b", r"\\begin{equation}"), (r"\\ee\b", r"\\end{equation}"),
              (r"\\beN\b", r"\\begin{equation*}"), (r"\\eeN\b", r"\\end{equation*}"),
              (r"\\bea\b", r"\\begin{eqnarray}"), (r"\\eea\b", r"\\end{eqnarray}"),
              (r"\\beaN\b", r"\\begin{eqnarray*}"), (r"\\eeaN\b", r"\\end{eqnarray*}"),
              (r"\\bdm\b", r"\\begin{displaymath}"), (r"\\edm\b", r"\\end{displaymath}"),
              (r"\\bsubeqs\b", r"\\begin{subequations}"), (r"\\esubeqs\b", r"\\end{subequations}")]

MATH_ENVS = ("equation","equation*","align","align*","eqnarray","eqnarray*")

PREAMBLE = r"""$$
\newcommand{\bm}[1]{\boldsymbol{#1}}
\newcommand{\wick}[1]{\overline{#1}}
\newcommand{\matr}[1]{\boldsymbol{#1}}
\newcommand{\bfv}[1]{\boldsymbol{#1}}
\renewcommand{\vec}[1]{\boldsymbol{#1}}
\newcommand{\uvec}[1]{\boldsymbol{\hat{#1}}}
\newcommand{\op}[1]{\widehat{#1}}
\newcommand{\Op}[1]{\boldsymbol{\widehat{#1}}}
\newcommand{\OP}[1]{\boldsymbol{\widehat{#1}}}
\newcommand{\Det}[1]{|\boldsymbol{#1}|}
\newcommand{\bigO}{\mathcal{O}}
\newcommand{\var}{\mathrm{Var}}
\newcommand{\cov}{\mathrm{Cov}}
\newcommand{\real}[1]{\mathrm{Re}\left\{#1\right\}}
\newcommand{\ud}[1]{d#1}
\newcommand{\udd}[1]{d^2#1}
\newcommand{\mean}[1]{\langle #1 \rangle}
\newcommand{\overlap}[2]{\langle #1 | #2 \rangle}
\newcommand{\bracket}[3]{\langle #1 | #2 | #3 \rangle}
\newcommand{\projection}[2]{| #1 \rangle \langle #2 |}
\newcommand{\brab}[1]{\big\langle #1 \big|}
\newcommand{\ketb}[1]{\big| #1 \big\rangle}
\newcommand{\bket}[1]{\vert #1\rangle}
\newcommand{\bbra}[1]{\langle #1\vert}
\newcommand{\ketbra}[2]{\vert #1\rangle\langle #2\vert}
\newcommand{\braket}[2]{\langle #1\vert #2\rangle}
$$"""

def strip_comments(s):
    """Strip LaTeX %-comments, but never inside a verbatim listing, where a
    bare % is legitimate Python (a format specifier, a modulo, an f-string)."""
    out=[]; in_code=False
    for line in s.split("\n"):
        if re.match(r"\s*\\begin\{(Python|C\+\+|PythonShow|QSharp|Shell)\}", line):
            in_code=True; out.append(line); continue
        if re.match(r"\s*\\end\{(Python|C\+\+|PythonShow|QSharp|Shell)\}", line):
            in_code=False; out.append(line); continue
        if in_code:
            out.append(line); continue
        i=0; res=""
        while i < len(line):
            if line[i]=="%" and (i==0 or line[i-1]!="\\"):
                break
            res+=line[i]; i+=1
        out.append(res)
    return "\n".join(out)

def source_path(key):
    stem = f"chapter{key}" if isinstance(key, int) else key
    return SOURCE_OVERRIDES.get(key, f"{SRC}/{stem}.tex")


def read(key):
    """Read a source by key: an int for chapterN.tex, a string for a named
    file such as appendix.tex (whose \\input{linalg} is followed)."""
    s = strip_comments(open(source_path(key)).read())
    # follow one level of \input{file}
    s = re.sub(r"\\input\{([^}]*)\}",
               lambda m: strip_comments(open(f"{SRC}/{m.group(1)}.tex").read()), s)
    for a, b in SHORTHANDS:
        s = re.sub(a, b, s)
    s = expand_locations(s)
    # line-break hints inside \texttt{} paths carry no meaning in a notebook
    s = re.sub(r"\\allowbreak\s*", "", s)
    return s

def _location_urls():
    """The addresses \\courserepo, \\programsurl, \\notebooksurl and
    \\notebookfileurl defined in the root file: where the programs and the
    notebooks are published (doc/LectureMaterial of the course repository)."""
    book = strip_comments(open(f"{SRC}/{BOOK_TEX}").read())
    urls = dict(re.findall(r"\\newcommand\{\\(courserepo|programsurl|notebooksurl|notebookfileurl)\}\{([^}]*)\}", book))
    for name in urls:
        urls[name] = urls[name].replace("\\courserepo", urls.get("courserepo", ""))
    return urls

def expand_locations(s):
    """Expand the location macros of the root file (\\progroot, \\progdir{},
    \\progfile{}{}, \\nbroot, \\nbdir{}, \\nbfile{}{}) into \\href{}{\\texttt{}},
    which inline() turns into a markdown link, and the address macros into
    their values."""
    u = _location_urls()
    if len(u) < 4:
        return s
    P, N, NF = u["programsurl"], u["notebooksurl"], u["notebookfileurl"]
    link = lambda url, path: "\\href{" + url + "}{\\texttt{LectureMaterial/" + path + "}}"
    s = re.sub(r"\\progfile\{([^}]*)\}\{([^}]*)\}", lambda m: link(f"{P}/{m.group(1)}", f"BookPrograms/{m.group(1)}/{m.group(2)}"), s)
    s = re.sub(r"\\progdir\{([^}]*)\}", lambda m: link(f"{P}/{m.group(1)}", f"BookPrograms/{m.group(1)}/"), s)
    s = re.sub(r"\\progroot(?:\{\})?", lambda m: link(P, "BookPrograms/"), s)
    s = re.sub(r"\\nbfile\{([^}]*)\}\{([^}]*)\}", lambda m: link(f"{NF}/{m.group(1)}/{m.group(2)}.ipynb", f"Notebooks/{m.group(1)}/{m.group(2)}.ipynb"), s)
    s = re.sub(r"\\nbdir\{([^}]*)\}", lambda m: link(f"{N}/{m.group(1)}", f"Notebooks/{m.group(1)}/"), s)
    s = re.sub(r"\\nbroot(?:\{\})?", lambda m: link(N, "Notebooks/"), s)
    for name in ("notebookfileurl", "notebooksurl", "programsurl", "courserepo"):
        s = re.sub(r"\\" + name + r"(?![A-Za-z])", lambda m: u[name], s)
    return s

def _book_chapters():
    """(title, abstract) for every \\chapter of book.tex, main matter first,
    then the appendices; the author assignment after a comma is stripped."""
    book = strip_comments(open(f"{SRC}/{BOOK_TEX}").read())
    main, _, app = book.partition("\\appendix")
    out = {}
    for part, keys in ((main, CHAPTERS), (app, ["A", "B"])):
        found = re.findall(r"\\chapter\{(.*?)\}\s*\\abstract\{(.*?)\n\}", part, re.S)
        for key, (title, abstract) in zip(keys, found):
            title = title.strip()
            out[key] = (title, abstract.strip())
    return out

BOOK = _book_chapters()

def chapter_title(s, key):
    """Chapter title from book.tex; the chapter file has no \\chapter line."""
    num = key if isinstance(key, int) else dict(SOURCES)[key]
    title = BOOK.get(num, (str(key), ""))[0]
    return title, None


def split_top_level(text, separator):
    """Split LaTeX rows/cells without splitting a nested matrix or brace group.

    This small scanner is intentionally not a general TeX parser. It handles
    the literal environments and brace groups used by the chapter sources.
    """
    parts, start, depth, environments, i = [], 0, 0, [], 0
    while i < len(text):
        if text[i] == "\\":
            env = re.match(r"\\(begin|end)\{([^}]+)\}", text[i:])
            if env:
                if env.group(1) == "begin":
                    environments.append(env.group(2))
                elif environments and environments[-1] == env.group(2):
                    environments.pop()
                i += env.end()
                continue
            if separator == r"\\" and text.startswith(separator, i) and not depth and not environments:
                parts.append(text[start:i])
                i += len(separator)
                # A row may have a spacing argument, e.g. \\[4pt].
                spacing = re.match(r"\*?(?:\s*\[[^\]]*\])?", text[i:])
                i += spacing.end()
                start = i
                continue
            command = re.match(r"\\(?:[A-Za-z]+|.)", text[i:], re.S)
            i += command.end() if command else 1
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth = max(0, depth - 1)
        elif text.startswith(separator, i) and not depth and not environments:
            parts.append(text[start:i])
            i += len(separator)
            start = i
            continue
        i += 1
    parts.append(text[start:])
    return parts


# Number every display row, including unlabelled rows, in source order.
# The key retains the original body so conversion needs no mutable counter.
MATH_NUMBERS = {}

# ---------------------------------------------------------------- pass 1
def build_maps():
    eqnum, secname, chapname, tabnum, fignum, thmnum = {}, {}, {}, {}, {}, {}
    for key, num in SOURCES:
        if not os.path.exists(source_path(key)):
            continue
        s = read(key)
        title, _ = chapter_title(s, key)
        # exercises: \item \label{ex:...} in document order
        for k, lm in enumerate(re.finditer(r"\\item\s*\\label\{(ex:[^}]*)\}", s)):
            thmnum[lm.group(1)] = str(k + 1)  # enumerate restarts in each chapter
        # every chap: label, not only the first -- Chapter 7 carries both
        # \label{chap:trees} and \label{chap:ensemble}, and both are referenced.
        for lm in re.finditer(r"\\label\{(chap:[^}]*)\}", s):
            chapname[lm.group(1)] = (num, title)
        # section / subsection labels -> title
        for sm in re.finditer(r"\\(sub)?section\*?\{(.*?)\}\s*\n\s*\\label\{([^}]*)\}", s, re.S):
            secname[sm.group(3)] = sm.group(2).strip()
        # any other sec: label (a second label on a heading, or a label on a
        # run-in heading) names the heading it follows
        heads = [(m.start(), m.group(2).strip())
                 for m in re.finditer(r"\\(sub)?section\*?\{(.*?)\}", s, re.S)]
        for lm in re.finditer(r"\\label\{(sec:[^}]*)\}", s):
            if lm.group(1) not in secname:
                before = [title_ for pos, title_ in heads if pos < lm.start()]
                if before: secname[lm.group(1)] = before[-1]
        if num is None:
            continue          # unnumbered source: nothing to number
        # table numbering
        tn = 0
        for tm2 in re.finditer(r"\\begin\{table\}(.*?)\\end\{table\}", s, re.S):
            tn += 1
            for l in re.findall(r"\\label\{(tab:[^}]*)\}", tm2.group(1)): tabnum[l] = f"{num}.{tn}"
        # figure numbering, in document order
        fn = 0
        for fm2 in re.finditer(r"\\begin\{figure\}(.*?)\\end\{figure\}", s, re.S):
            fn += 1
            for l in re.findall(r"\\label\{(fig:[^}]*)\}", fm2.group(1)): fignum[l] = f"{num}.{fn}"
        # theorem-like environments.  book.tex loads svmono with envcountsame
        # and envcountchap, so all six share a single counter per chapter.
        tk = 0
        for tm3 in re.finditer(r"\\begin\{(theorem|proposition|lemma|corollary|definition|example)\}"
                               r"(.*?)\\end\{\1\}", s, re.S):
            tk += 1
            for l in re.findall(r"\\label\{([^}]*)\}", tm3.group(2)):
                # A theorem can contain numbered equations with their own labels.
                if not l.startswith("eq:"):
                    thmnum[l] = f"{num}.{tk}"
        # equation numbering, in document order
        n = 0
        for em in re.finditer(r"\\begin\{(equation|align|eqnarray)\}(.*?)\\end\{\1\}", s, re.S):
            body = em.group(2)
            labels = re.findall(r"\\label\{([^}]*)\}", body)
            if em.group(1) in ("align","eqnarray"):
                # Nested matrix rows do not advance the equation counter.
                rows = split_top_level(body, r"\\")
                numbers = []
                for r in rows:
                    ls = re.findall(r"\\label\{([^}]*)\}", r)
                    if not r.strip() or re.search(r"\\(?:nonumber|notag)\b", r):
                        numbers.append(None)
                        continue
                    n += 1
                    numbers.append(f"{num}.{n}")
                    for l in ls: eqnum[l] = f"{num}.{n}"
                MATH_NUMBERS[(key, em.group(1), body.strip())] = numbers
            else:
                n += 1
                for l in labels: eqnum[l] = f"{num}.{n}"
                MATH_NUMBERS[(key, em.group(1), body.strip())] = [f"{num}.{n}"]
    return eqnum, secname, chapname, tabnum, fignum, thmnum

EQ, SEC, CHAP, TAB, FIG, THM = build_maps()

def resolve_ref(label, mathmode=False):
    """Return the bare reference text; the source already supplies
    'Eq.~(...)', 'Chapter~', 'Section~' and so on.  Inside math a section
    title is set plain, since markdown emphasis would be shown literally."""
    if label in EQ:   return EQ[label]
    if label in TAB:  return TAB[label]
    if label in FIG:  return FIG[label]
    if label in THM:  return THM[label]
    if label in CHAP:
        num, title = CHAP[label]
        # the introduction has no number; name it instead
        if num is not None: return str(num)
        return title if mathmode else f"*{title}*"
    if label in SEC:  return SEC[label] if mathmode else f"*{SEC[label]}*"
    return label

def resolve_refs_in_math(text):
    """Cross-references also occur inside display math, in \\text{...} labels."""
    return re.sub(r"\\ref\{([^}]*)\}",
                  lambda m: resolve_ref(m.group(1), True), text)

# ---------------------------------------------------------------- inline
def inline(s):
    _st = []
    def _stash(m):
        _st.append(m.group(0)); return f"\x01M{len(_st)-1}\x01"
    s = re.sub(r"\$\$.*?\$\$", _stash, s, flags=re.S)
    s = re.sub(r"\\begin\{(?:equation|align)\*\}.*?\\end\{(?:equation|align)\*\}", _stash, s, flags=re.S)
    s = re.sub(r"\$(?:[^$\n]|\n(?!\n))*?\$", _stash, s)
    s = re.sub(r"\\(?:Eq|Section|Chapter|Table|Figure)?~?\\?ref\{([^}]*)\}",
               lambda m: resolve_ref(m.group(1)), s)
    s = re.sub(r"\\ref\{([^}]*)\}", lambda m: resolve_ref(m.group(1)), s)
    s = re.sub(r"\\cite\{([^}]*)\}", lambda m: f"[{m.group(1)}]", s)
    s = re.sub(r"\\index\{[^}]*\}", "", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"\\emph\{(.*?)\}", r"*\1*", s, flags=re.S)
    s = re.sub(r"\\textbf\{(.*?)\}", r"**\1**", s, flags=re.S)
    s = re.sub(r"\\textit\{(.*?)\}", r"*\1*", s, flags=re.S)
    s = re.sub(r"\\texttt\{(.*?)\}", lambda m: "`"+m.group(1).replace("\\_","_").replace("\\","")+"`", s, flags=re.S)
    s = re.sub(r"\\href\{([^}]*)\}\{([^}]*)\}", r"[\2](\1)", s)
    s = re.sub(r"\\url\{([^}]*)\}", r"<\1>", s)
    # a footnote whose whole content is a URL becomes a link on the word it is
    # attached to, which reads far better on screen than a parenthetical URL
    s = re.sub(r"([\w.\-)\]]+)([,.;:]?)\s*\\footnote\{<([^>]*)>\}",
               lambda m: f"[{m.group(1)}]({m.group(3)}){m.group(2)}", s)
    s = re.sub(r"\\footnote\{(.*?)\}", r" (\1)", s, flags=re.S)
    # Common text accents (math is protected above).
    for letter, accent in {"U": "Ü", "O": "Ö", "A": "Ä"}.items():
        s = s.replace('\\"' + letter, accent).replace('\\"{' + letter + '}', accent)
    # accented names in prose (Havl\'{\i}\v{c}ek, Sch\"olkopf, M{\o}ller, ...)
    for a, b in [(r"\\'\{\\i\}", "í"), (r"\\v\{c\}", "č"), (r"\\v\{s\}", "š"), (r"\\v\{z\}", "ž"),
                 (r"\\'\{?a\}?", "á"), (r"\\'\{?e\}?", "é"), (r"\\'\{?i\}?", "í"), (r"\\'\{?o\}?", "ó"),
                 (r"\\'\{?u\}?", "ú"), (r'\\"\{?a\}?', "ä"), (r'\\"\{?o\}?', "ö"), (r'\\"\{?u\}?', "ü"),
                 (r"\{?\\o\b\}?", "ø"), (r"\{?\\O\b\}?", "Ø"), (r"\\aa\b", "å"), (r"\\ss\b", "ß")]:
        s = re.sub(a, b, s)
    s = s.replace("\\%","%").replace("\\&","&").replace("\\#","#")
    s = re.sub(r"(?<!`)``(?!`)", '"', s)
    s = s.replace("''", '"')
    # text-mode LaTeX that legitimately appears outside math
    for a,b in [(r"\\ldots","..."), (r"\\dots","..."), (r"\\cdots","..."),
                (r"\\times"," x "), (r"\\ ", " "), (r"\\,", " "), (r"\\;", " "),
                (r"\\quad","  "), (r"\\qquad","    "), (r"\\hspace\{[^}]*\}"," "),
                (r"\\vspace\{[^}]*\}",""), (r"\\smallskip",""), (r"\\medskip",""),
                (r"\\bigskip",""), (r"\\/",""), (r"\\@","")]:
        s = re.sub(a, b, s)
    s = re.sub(r"\\-", "", s)
    s = s.replace("~"," ")
    s = re.sub(r"\\\\(?![a-zA-Z])", "  \n", s)
    s = re.sub(r"\x01M(\d+)\x01",
               lambda m: resolve_refs_in_math(_st[int(m.group(1))]), s)
    return s

MULTICOL = re.compile(r"\\multicolumn\{(\d+)\}\{.*?\}\{(.*)\}\s*$", re.S)

def tabular_to_md(body):
    body = re.sub(r"\\(top|mid|bottom)rule","",body)
    # \tabularnewline (needed after \raggedright in p{} cells) is a plain
    # row end for a markdown table; alignment commands carry no meaning there
    body = re.sub(r"\\tabularnewline(\[[^\]]*\])?", r"\\\\", body)
    body = re.sub(r"\\(raggedright|raggedleft|centering|arraybackslash)\b","",body)
    body = re.sub(r"\\addlinespace(\[[^\]]*\])?","",body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?(\[[^\]]*\])?(\{[^}]*\})?","",body)
    body = re.sub(r"\\hline","",body)
    body = re.sub(r"\\noalign\{[^}]*\}","",body)
    raw=[r.strip() for r in split_top_level(body, r"\\") if r.strip()]
    # a row is either a \multicolumn banner spanning the table, or ordinary cells
    rows=[]
    for r in raw:
        m = MULTICOL.match(r)
        if m and len(split_top_level(r, "&")) == 1:
            rows.append((int(m.group(1)), [m.group(2)]))
        else:
            # a \multicolumn inside an ordinary row (a group heading over some
            # columns) becomes its text followed by empty cells
            r = re.sub(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
                       lambda mm: mm.group(2) + " &" * (int(mm.group(1)) - 1), r)
            rows.append((None, [c.strip() for c in split_top_level(r, "&")]))
    ncols = max([len(c) for span,c in rows if span is None] or [1])
    out=[]
    for i,(span,cells) in enumerate(rows):
        # a markdown cell must be a single line, so fold the LaTeX line breaks
        cells = [re.sub(r"\s+", " ", inline(c)).strip() for c in cells]
        cells = [c.replace("\\|", r"\Vert ").replace("|", r"\vert ") for c in cells]
        cells += [""]*(ncols-len(cells))            # pad banners and short rows
        out.append("| "+" | ".join(cells[:ncols])+" |")
        if i==0: out.append("|"+"|".join(["---"]*ncols)+"|")
    return "\n".join(out)

def fignumber(inner):
    """'Figure 17.3: ' for a figure environment whose label we numbered."""
    lm = re.search(r"\\label\{(fig:[^}]*)\}", inner)
    return f"Figure {FIG[lm.group(1)]}: " if lm and lm.group(1) in FIG else ""

def tabnumber(inner):
    lm = re.search(r"\\label\{(tab:[^}]*)\}", inner)
    return f"Table {TAB[lm.group(1)]}: " if lm and lm.group(1) in TAB else ""

def convert_prose(s, chnum):
    s = re.sub(r"\\begin\{minipage\}\{\\linewidth\}|\\end\{minipage\}", "", s)
    s = re.sub(r"\\index\{(?:[^{}]|\{[^{}]*\})*\}", "", s)

    # figures -> markdown image + italic caption.  The .pdf used by LaTeX has a
    # .png twin written by the same BookFigures script; point at the .png and
    # make the path relative to doc/LectureNotes.
    def fig_repl(m):
        inner = m.group(1)
        gm = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]*)\}", inner)
        cm = re.search(r"\\caption\{(.*?)\}\s*(?:\\label|\\end)", inner, re.S)
        if not gm:
            # A TikZ schematic rather than a generated plot.  These are rendered
            # to PNG by BookFigures/render_tikz.py and named after their label.
            if "tikzpicture" in inner and DIRS.get(chnum):
                lm = re.search(r"\\label\{fig:([A-Za-z0-9_-]+)\}", inner)
                if lm:
                    cm2 = re.search(r"\\caption\{(.*?)\}\s*\\label", inner, re.S)
                    cap2 = inline(cm2.group(1)).strip().replace("\n", " ") if cm2 else ""
                    alt2 = re.sub(r"[^A-Za-z0-9 ,.-]", "",
                                  re.sub(r"\$[^$]*\$", "", cap2)).strip()[:70]
                    p = f"../../BookFigures/{DIRS[chnum]}/{lm.group(1)}.png"
                    return f"\n\n![{alt2}]({p})\n\n*{fignumber(inner)}{cap2}*\n\n"
            return ""
        path = "../../" + gm.group(1) + ".png"
        cap = inline(cm.group(1)).strip().replace("\n", " ") if cm else ""
        alt = re.sub(r"\\$[^$]*\\$", "", cap)          # no math in the alt text
        alt = re.sub(r"[^A-Za-z0-9 ,.-]", "", alt).strip()[:70]
        return f"\n\n![{alt}]({path})\n\n*{fignumber(inner)}{cap}*\n\n"
    s = re.sub(r"\\begin\{figure\}\[?[^\]]*\]?(.*?)\\end\{figure\}",
               fig_repl, s, flags=re.S)
    # tables
    def table_repl(m):
        inner=m.group(1)
        # the column specification may itself contain braces, as in {@{}clp{9cm}@{}}
        tm=re.findall(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}(.*?)\\end\{tabular\}",
                     inner, re.S)
        cm=re.search(r"\\caption\{(.*?)\}\s*(?:\\label|\Z)", inner, re.S)
        md = "\n\n".join(tabular_to_md(body) for body in tm)
        cap = ("\n\n*"+tabnumber(inner)+inline(cm.group(1)).strip()+"*") if cm else ""
        return "\n\n"+md+cap+"\n\n"
    s = re.sub(r"\\begin\{table\}\[?[^\]]*\]?(.*?)\\end\{table\}", table_repl, s, flags=re.S)
    s = re.sub(r"\\begin\{center\}(.*?)\\end\{center\}", lambda m: table_repl(m), s, flags=re.S)

    # notebox -> admonition
    def note_repl(m):
        inner = convert_prose(m.group(1), chnum).strip()
        title = "Note"
        tm = re.match(r"\*\*(.*?)\*\*\s*", inner)
        if tm:
            title = tm.group(1).rstrip(".")
            inner = inner[tm.end():]
        body = "\n".join("  "+l if l.strip() else "" for l in inner.split("\n"))
        return f"\n\n```{{admonition}} {title}\n:class: tip\n{inner}\n```\n\n"
    s = re.sub(r"\\begin\{notebox\}(.*?)\\end\{notebox\}", note_repl, s, flags=re.S)

    # theorem-like environments -> titled admonitions (Chapter 10 onwards)
    THMENV = {"theorem": "Theorem", "proposition": "Proposition",
              "lemma": "Lemma", "corollary": "Corollary",
              "definition": "Definition", "example": "Example"}
    def thm_repl(env, cls):
        def _f(m):
            opt, body = m.group(1), m.group(2)
            name = re.sub(r"^\[|\]$", "", opt or "").strip()
            lab = re.search(r"\\label\{([^}]*)\}", body)
            numtxt = f" {THM[lab.group(1)]}" if lab and lab.group(1) in THM else ""
            title = THMENV[env] + numtxt + (f" ({name})" if name else "")
            inner = convert_prose(body, chnum).strip()
            return f"\n\n```{{admonition}} {title}\n:class: {cls}\n{inner}\n```\n\n"
        return _f
    for env, cls in [(e, "important") for e in THMENV]:
        s = re.sub(r"\\begin\{" + env + r"\}(\[[^\]]*\])?(.*?)\\end\{" + env + r"\}",
                   thm_repl(env, cls), s, flags=re.S)
    def proof_repl(m):
        inner = convert_prose(m.group(1), chnum).strip()
        return f"\n\n```{{admonition}} Proof\n:class: note\n{inner}\n```\n\n"
    s = re.sub(r"\\begin\{proof\}(.*?)\\end\{proof\}", proof_repl, s, flags=re.S)

    # display math.  Bodies of theorem-like environments, noteboxes and
    # proofs were converted by a recursive convert_prose call above, so
    # their math is already in its final form; protect it, otherwise the
    # \begin{align} inside a finished $$...$$ block (or a bare tagged
    # equation*) would be matched and wrapped a second time.
    done = []
    def _keep(m):
        txt = m.group(0)
        if txt.startswith("\\begin{equation*}") and "\\tag{" not in txt:
            return txt          # a plain equation* from the LaTeX source
        done.append(txt); return f"\x02D{len(done)-1}\x02"
    s = re.sub(r"\$\$.*?\$\$", _keep, s, flags=re.S)
    s = re.sub(r"\\begin\{(?:equation|align)\*\}.*?\\end\{(?:equation|align)\*\}", _keep, s, flags=re.S)
    def math_repl(m):
        env, body = m.group(1), m.group(2)
        numbers = MATH_NUMBERS.get((chnum, env, body.strip()), [])
        if env.startswith("equation"):
            labels = re.findall(r"\\label\{([^}]*)\}", body)
            num = numbers[0] if numbers else next((EQ[l] for l in labels if l in EQ), None)
            tag = r"\tag{" + num + "}" if num else ""
            body = re.sub(r"\\label\{[^}]*\}", "", body)
            if tag and r"\\" in body:
                return "\n\n\\begin{equation*}\n" + body.strip() + tag + "\n\\end{equation*}\n\n"
            return "\n\n$$\n" + body.strip() + tag + "\n$$\n\n"
        rows = []
        for i, row in enumerate(split_top_level(body, r"\\")):
            if not row.strip():
                continue
            labels = re.findall(r"\\label\{([^}]*)\}", row)
            num = numbers[i] if i < len(numbers) else next((EQ[l] for l in labels if l in EQ), None)
            row = re.sub(r"\\label\{[^}]*\}|\\(?:nonumber|notag)\b", "", row).strip()
            if env.startswith("eqnarray"):
                # eqnarray has left, relation, right columns; align has two.
                columns = split_top_level(row, "&")
                if len(columns) == 3:
                    row = columns[0] + "&" + columns[1] + columns[2]
            if num:
                row += r"\tag{" + num + "}"
            rows.append(row)
        # A bare amsmath environment supports independent explicit row tags
        # in both Jupyter MathJax and Jupyter Book's amsmath extension.
        return "\n\n\\begin{align*}\n" + "\\\\\n".join(rows) + "\n\\end{align*}\n\n"
    s = re.sub(r"\\begin\{(equation\*?|align\*?|eqnarray\*?)\}(.*?)\\end\{\1\}", math_repl, s, flags=re.S)
    s = re.sub(r"(?<!\\)\\\[(.*?)(?<!\\)\\\]",
               lambda m: "\n\n$$\n"+m.group(1).strip()+"\n$$\n\n", s, flags=re.S)
    s = re.sub(r"\x02D(\d+)\x02", lambda m: done[int(m.group(1))], s)

    # lists, innermost first so that nesting is handled correctly
    def list_repl(body, ordered, indent):
        items = re.split(r"\\item\s", body)[1:]
        pad = "    " * indent
        out = []
        for i, t in enumerate(items):
            t = inline(t).strip()
            marker = f"{i+1}." if ordered else "-"
            lines = t.split("\n")
            first = pad + marker + " " + lines[0].strip()
            rest = [pad + "   " + l.strip() if l.strip() else "" for l in lines[1:]]
            out.append("\n".join([first] + rest))
        return "\n\n" + "\n".join(out) + "\n\n"

    def expand_lists(text, indent=0):
        pat = re.compile(r"\\begin\{(itemize|enumerate)\}"
                         r"((?:(?!\\begin\{(?:itemize|enumerate)\}).)*?)"
                         r"\\end\{\1\}", re.S)
        while True:
            m = pat.search(text)
            if not m: break
            text = text[:m.start()] + list_repl(m.group(2), m.group(1)=="enumerate",
                                                indent) + text[m.end():]
        return text
    s = expand_lists(s)
    # description lists: \item[label] text -> - **label** text
    def desc_repl(m):
        items = re.split(r"\\item\[", m.group(1))[1:]
        out = []
        for t in items:
            lab, rest = t.split("]", 1)
            out.append("- **" + inline(lab).strip() + "** " + re.sub(r"\s+", " ", inline(rest)).strip())
        return "\n\n" + "\n".join(out) + "\n\n"
    s = re.sub(r"\\begin\{description\}(.*?)\\end\{description\}", desc_repl, s, flags=re.S)
    s = re.sub(r"\\textsc\{(.*?)\}", lambda m: m.group(1).upper(), s)
    s = re.sub(r"\\sloppy\b", "", s)

    # sectioning.  The title may itself contain braces -- a heading such as
    # \subsection{Against Chapter~\ref{chap:lreg}} is common -- so the argument
    # is matched with one level of nesting allowed rather than non-greedily.
    ARG = r"\{((?:[^{}]|\{[^{}]*\})*)\}"
    s = re.sub(r"\\section\*?"+ARG, lambda m: "\n\n## "+inline(m.group(1))+"\n", s, flags=re.S)
    s = re.sub(r"\\subsection\*?"+ARG, lambda m: "\n\n### "+inline(m.group(1))+"\n", s, flags=re.S)
    s = re.sub(r"\\paragraph"+ARG, lambda m: "\n\n**"+inline(m.group(1)).rstrip(".")+".** ", s, flags=re.S)
    # svmono run-in headings (\runinhead{Title} Text ...) -> bold lead-in
    s = re.sub(r"\\(?:sub)?runinhead"+ARG, lambda m: "\n\n**"+inline(m.group(1)).rstrip(".")+("" if inline(m.group(1)).rstrip().endswith(("?", "!", ":")) else ".")+"** ", s, flags=re.S)
    s = re.sub(r"\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}", "", s)
    s = re.sub(r"\\chaptermark\{[^}]*\}", "", s)
    # front-matter bookkeeping that carries no meaning in a notebook
    s = re.sub(r"\\markboth\{[^}]*\}\{[^}]*\}", "", s)
    s = re.sub(r"\\setcounter\{[^}]*\}\{[^}]*\}", "", s)
    s = re.sub(r"\\(clearemptydoublepage|newpage|noindent|centering|toprule|midrule|bottomrule|addlinespace|phantomsection|par|allowbreak|raggedright)\b", "", s)
    s = re.sub(r"\\(small|footnotesize|scriptsize|normalsize|large|Large)\b", "", s)
    s = re.sub(r"\\renewcommand\{[^}]*\}\{[^}]*\}", "", s)
    s = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", s)

    # protect math so that the text-mode substitutions in inline() cannot
    # reach inside it
    store = []
    def stash(m):
        store.append(m.group(0)); return f"\x00MATH{len(store)-1}\x00"
    s = re.sub(r"\$\$.*?\$\$", stash, s, flags=re.S)
    # bare starred environments emitted by math_repl for tagged multi-line
    # equations (see the comment there) need the same protection
    s = re.sub(r"\\begin\{(?:equation|align)\*\}.*?\\end\{(?:equation|align)\*\}", stash, s, flags=re.S)
    s = re.sub(r"\$(?:[^$\n]|\n(?!\n))*?\$", stash, s)

    s = inline(s)

    s = re.sub(r"\x00MATH(\d+)\x00",
               lambda m: resolve_refs_in_math(store[int(m.group(1))]), s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def convert_chapter(key, num=None):
    """Convert one source.  `key` selects the file, `num` the chapter number
    used in the heading; a source with num=None gets an unnumbered heading."""
    if num is None and isinstance(key, int): num = key
    ch = key                                  # figure-directory key
    s = read(key)
    s = re.sub(r"\\begin\{minipage\}(?:\[[^\]]*\])?\{[^}]*\}|\\end\{minipage\}", "", s)
    title, _ = chapter_title(s, key)
    s = re.sub(r"^\s*\\chaptermark\{[^}]*\}\s*\n","",s)
    s = re.sub(r"^\s*\\label\{[^}]*\}\s*\n","",s)
    kind = "Appendix" if isinstance(num, str) else "Chapter"
    head = f"# {kind} {num}: {title}"
    abstract = BOOK.get(num, ("", ""))[1]
    abstract_md = convert_prose(abstract, ch) if abstract else ""

    BOOTSTRAP = ("# Put every BookPrograms/chapter*/ and BookPrograms/common/ on sys.path\n"
                 "import sys, pathlib\n"
                 "root = pathlib.Path.cwd().resolve()\n"
                 "while not (root / 'BookPrograms').is_dir() and root.parent != root:\n"
                 "    root = root.parent\n"
                 "sys.path[:0] = sorted(str(p) for p in (root / 'BookPrograms').iterdir() if p.is_dir())\n"
                 "import numpy as np\n") + EXTRA_BOOTSTRAP.get(key, "")
    cells=[{"cell_type":"markdown","metadata":{},
            "source":[head+"\n"] + (["\n", "*" + abstract_md.replace("\n", " ") + "*\n"] if abstract_md else [])},
           {"cell_type":"markdown","metadata":{},
            "source":["<!-- Macro definitions for MathJax, mirroring bookfys5419.tex -->\n", PREAMBLE]},
           {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],
            "source":[l+"\n" for l in BOOTSTRAP.split("\n") if l]}]

    shown = []
    def stash_shown(m):
        shown.append("```" + SHOWN[m.group(1)] + "\n" + m.group(2).rstrip("\n") + "\n```")
        return f"\n\nSHOWNLISTING{len(shown) - 1}X\n\n"
    s = re.sub(r"\\begin\{(QSharp|Shell|PythonShow)\}\{\}\n(.*?)\\end\{\1\}", stash_shown, s, flags=re.S)

    parts = re.split(r"\\begin\{Python\}\{\}\n(.*?)\\end\{Python\}", s, flags=re.S)
    for i,part in enumerate(parts):
        if i % 2 == 0:
            md = convert_prose(part, ch)
            md = re.sub(r"SHOWNLISTING(\d+)X", lambda m: shown[int(m.group(1))], md)
            if md:
                # split into one cell per section/subsection so the notebook
                # stays navigable rather than one enormous cell
                chunks, cur = [], []
                for line in md.split("\n"):
                    if line.startswith("## ") and cur and any(x.strip() for x in cur):
                        chunks.append("\n".join(cur).strip()); cur=[line]
                    else:
                        cur.append(line)
                if cur: chunks.append("\n".join(cur).strip())
                for chunk in chunks:
                    if chunk:
                        cells.append({"cell_type":"markdown","metadata":{},
                                      "source":[l+"\n" for l in chunk.split("\n")]})
        else:
            code = part.rstrip("\n")
            try:
                ast.parse(code); is_output = False
            except SyntaxError:
                is_output = True          # captured program output, not source
            if is_output:
                cells.append({"cell_type":"markdown","metadata":{},
                              "source":["```\n"]+[l+"\n" for l in code.split("\n")]+["```\n"]})
            else:
                cells.append({"cell_type":"code","execution_count":None,"metadata":{},
                              "outputs":[], "source":[l+"\n" for l in code.split("\n")]})
    # one cell per program of the closing "Programs for this chapter" list,
    # so that the executed notebook shows every number and figure of the text
    progs = re.findall(r"\\item\[\\texttt\{([^}]*\.py)\}\]", s)
    progs = [p.replace("\\_", "_") for p in progs]
    if progs:
        folder = f"chapter{key}" if isinstance(key, int) else DIRS[key]
        cells.append({"cell_type":"markdown","metadata":{},
                      "source":["## Running the programs of this chapter\n", "\n",
                                "Each cell below runs one of the programs listed above as a script and shows the figures it writes to `BookFigures/`.\n"]})
        for p in progs:
            rel = p if "/" in p else f"{folder}/{p}"
            if isinstance(key, int):
                run = f"runpy.run_path(str(root / 'BookPrograms' / '{rel}'), run_name='__main__')\n"
            else:
                # appendix programs take command-line options and stop with a
                # message when the framework they demonstrate is not installed
                run = (f"sys.argv = ['{p}']\n"
                       "gc.collect()\n"
                       "try:\n"
                       f"    runpy.run_path(str(root / 'BookPrograms' / '{rel}'), run_name='__main__')\n"
                       "except SystemExit as stop:\n"
                       "    if isinstance(stop.code, str): print(stop.code)\n")
            code = ("import runpy, time\n"
                    "from IPython.display import Image, display\n"
                    "t0 = time.time()\n"
                    + run +
                    f"for png in sorted((root / 'BookFigures' / '{folder}').glob('*.png')):\n"
                    "    if png.stat().st_mtime >= t0:\n"
                    "        display(Image(str(png)))\n")
            cells.append({"cell_type":"code","execution_count":None,"metadata":{},
                          "outputs":[], "source":[l+"\n" for l in code.split("\n") if l]})
    for c in cells: c["id"] = uuid.uuid4().hex[:12]
    nb={"cells":cells,
        "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                    "language_info":{"name":"python"}},
        "nbformat":4,"nbformat_minor":5}
    return nb

if __name__ == "__main__":
    out = CLI.out
    # optional second argument: a comma separated list of sources to rebuild,
    # e.g. "17,introduction,conclusions".  Default is everything.
    wanted = None
    if CLI.chapters:
        wanted = {int(x) if x.strip().isdigit() else x.strip()
                  for x in CLI.chapters.split(",")}
    # render the TikZ figures of the requested chapters first
    try:
        import render_tikz
        for key, num in SOURCES:
            if (wanted is None or key in wanted) and os.path.exists(source_path(key)):
                render_tikz.render_chapter(key, source_path=source_path(key),
                                           outdir=f"{SRC}/BookFigures/{DIRS[key]}")
    except Exception as e:                       # pdflatex missing, etc.
        print("TikZ rendering skipped:", e)
    os.makedirs(out, exist_ok=True)
    for key, num in SOURCES:
        if wanted is not None and key not in wanted: continue
        stem = f"chapter{key}" if isinstance(key, int) else key
        if not os.path.exists(source_path(key)): continue
        nb = convert_chapter(key, num)
        folder = f"{out}/{stem}" if isinstance(key, int) else f"{out}/appendix{num}"
        os.makedirs(folder, exist_ok=True)
        with open(f"{folder}/{stem}.ipynb","w") as f: json.dump(nb,f,indent=1)
        nmd=sum(1 for c in nb["cells"] if c["cell_type"]=="markdown")
        ncode=sum(1 for c in nb["cells"] if c["cell_type"]=="code")
        print(f"{stem}.ipynb: {nmd} markdown, {ncode} code cells")
