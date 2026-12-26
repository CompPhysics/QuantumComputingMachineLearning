# Notebooks and the Jupyter Book of the FYS5419/9419 lecture notes

This folder is published as `doc/LectureMaterial/Notebooks` of the course repository, <https://github.com/CompPhysics/QuantumComputingMachineLearning> (branch `gh-pages`), beside the programs in [`doc/LectureMaterial/BookPrograms`](https://github.com/CompPhysics/QuantumComputingMachineLearning/tree/gh-pages/doc/LectureMaterial/BookPrograms); the text of the notes, the notebooks, `intro.md` and `_config.yml` point there. The commands below that regenerate the notebooks are run in the source tree of the notes (`doc/Book/BookFYS5419`), which holds the LaTeX files.

## Four semester projects

The [project guide](../SemesterProjects/Three_models.pdf) and
[student download](../SemesterProjects/FYS5419_projects.zip) accompany the
[paired levels](semester_project/pairing_project.ipynb),
[Heisenberg ring](semester_project/heisenberg_project.ipynb) and
[Hubbard ring](semester_project/hubbard_project.ipynb).
The ZIP includes the original Lipkin project too. Keep both `SemesterProjects/`
and `LipkinProject/` beside `Notebooks/` and `BookPrograms/` for the site build.
For single-notebook regeneration, run the following from this directory,
substituting `heisenberg` or `hubbard` for `pairing` as needed.

    python3 ../BookPrograms/semester_project/make_semester_notebook.py pairing > semester_project/pairing_project.ipynb
    jupyter nbconvert --to notebook --execute --inplace semester_project/pairing_project.ipynb

See the [setup guide](../SemesterProjects/README.md) for stage-by-stage execution
and [instructor notes](../SemesterProjects/instructor_notes.md) for the numerical checks.

### One Lipkin model across FYS5419/9419

The [semester notebook](lipkin_project/lipkin_project.ipynb) accompanies the
[project handout](../LipkinProject/Lipkin_project.pdf). Students can extract
the [student package](../LipkinProject/Lipkin_project.zip) to work from a
notebook with cleared outputs. The optional two-project route carries the
ground states prepared in Part I into the kernel and encoder comparisons
of Part II. Keep the saved training files between sessions.

Run `python3 -m jupyterlab lipkin_project/lipkin_project.ipynb` from this
directory to open the worked example. Its source is
[`make_project_notebook.py`](../BookPrograms/lipkin_project/make_project_notebook.py).
Keep `LipkinProject/` beside `BookPrograms/` and `Notebooks/` when building
the site so that the PDF and ZIP downloads on the landing page are available.

## The notebooks

One notebook per chapter, `chapterN/chapterN.ipynb`, **generated** from `../chapterN.tex` and `../BookPrograms/chapterN/` by

    cd doc/Book/BookFYS5419
    python3 BookPrograms/tex_to_notebook.py Notebooks        # all chapters
    python3 BookPrograms/tex_to_notebook.py Notebooks 9      # one chapter

and executed with

    cd Notebooks/chapter9 && jupyter nbconvert --to notebook --execute --inplace chapter9.ipynb

The notebook of Appendix A (tools and tutorials) is `appendixA/appendix1.ipynb`, generated from `../appendix1.tex` with

    python3 BookPrograms/tex_to_notebook.py Notebooks appendix1

Its Python listings are code cells; the Q# listings, the shell commands and the listings that need an account with a cloud service (`QSharp`, `Shell` and `PythonShow` environments of `bookfys5419.tex`) are shown as fenced code in markdown cells. Executing it needs Qiskit, the QDK and PennyLane (`pip install -r ../BookPrograms/appendixA/requirements.txt`) and takes about ten minutes; its first cell switches the automatic garbage collector off, because the Q# interpreter must release its objects on the thread that created them and Qiskit's primitives run in worker threads.

The notebook of Appendix B (numerical linear algebra) is `appendixB/appendix2.ipynb`, generated from `../appendix2.tex` with `python3 BookPrograms/tex_to_notebook.py Notebooks appendix2`. It needs NumPy and matplotlib only, imports the programs of `../BookPrograms/appendixB/` and executes in about fifteen seconds.

Never edit the notebooks by hand: change the `.tex` or the programs and regenerate. TikZ figures of a chapter are rendered to `../BookFigures/chapterN/<label>.png` by `BookPrograms/render_tikz.py` (needs `pdflatex` with the `standalone` class and `pdftoppm` or Ghostscript). The generator needs only the Python standard library; executing the notebooks needs `numpy`, `matplotlib`, `jupyter`/`nbconvert`. The slowest chapters are 6 (`vqe_models.py`), 7 (`trotter_pipeline.py`, `pairing_pipeline.py`), 11 (`barren.py`, `timedependent.py`) and 13 (`classical_data.py`). Chapters 1, 14 and 15 include short experiments on spin measurements, feedback and preparation error. The [reading guide](intro.md) links the six tensor-network laboratories in Chapters 3–7. [Chapter 7](chapter7/README.md) also compares four separate energy-estimation problems. The last experiment in Chapter 15 imports the DMRG and encoder implementations from Chapters 3 and 12.

The chapter numbers are those of `../bookfys5419.tex`: chapters 2, 3, 5, 6 and 7 come from chapters 2, 3 (+ a condensed 4), 6, 7 and 8 of the quantum-computing book (`doc/Book`), chapters 8 to 11 and 13 from chapters 1 to 4 and 5 of the quantum-machine-learning book (`doc/Book/BookQML`), chapter 4 (Hamiltonian simulation and time evolution) and chapter 12 (classical and quantum autoencoders) were written for the course, chapter 14 develops a control experiment for this course, and chapters 1 and 15 form a pair.

The full rebuild command `python3 build_book.py --regenerate --check` in this directory uses the LaTeX chapters and the generators for the four semester projects and all eleven laboratories. It requires nbformat and replaces the stored notebooks with unexecuted copies. Use `python3 build_book.py --check` alone to check paths, figures and citations without replacing any notebooks.

## The Jupyter Book

This folder is also the source of a [Jupyter Book](https://jupyterbook.org) (version 1.x) made of the chapter notebooks:

    cd doc/Book/BookFYS5419/Notebooks
    pip install -r requirements.txt          # once; pins jupyter-book < 2
    python3 build_book.py                    # writes _build/html/index.html
    python3 build_book.py --clean            # rebuild from scratch
    python3 build_book.py --check            # bibliography + consistency checks only
    python3 build_book.py --regenerate       # regenerate the notebooks of _toc.yml from the LaTeX first
    python3 build_book.py --execute          # re-execute every notebook during the build

| File | Role |
|---|---|
| `_config.yml` | Title, author, repository, MathJax and bibliography settings. `execute_notebooks: "off"`: the notebooks are committed with their outputs and the book shows those |
| `_toc.yml` | Table of contents with the introduction, semester projects, Parts I and II, outlook, appendices and references |
| `intro.md` | Landing page: what the notes are, chapter table, how to run the code |
| `references.md`, `references.bib` | Reference list. `references.bib` is **generated** by `build_book.py` from `../chapter*.bib` and `../appendix*.bib`; edit those files |
| `_ext/bibkeys.py` | Small Sphinx extension: the reference list is labelled by BibTeX key, because the notebooks print citations as `[Key2021]` |
| `build_book.py` | Merges the bibliographies, checks that every `_toc.yml` file and every figure exists, then calls `jupyter-book build .` |
| `requirements.txt` | Packages for building and for executing |
| `.gitignore` | Keeps `_build/` out of the repository |

Regenerate from the course sources. Chapter numbering, the opening and closing experiments and the control laboratory are specific to this edition.
