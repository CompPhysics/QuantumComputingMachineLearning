# Week 3, Thursday February 4, 2027

**Density matrices and Measurements**

## Semester plan

Topics in `README.md` of the course repository:

- Density matrices, entanglement and entropies

## Material

- Lecture notes: Sections 2.5.1-2.5.2 (pure and mixed states, partial trace), 2.6.1-2.6.3 (Bell states, separable and entangled states) and 2.6.5 (entropies); the Schmidt decomposition (2.6.4) is in week 4
- Material of spring 2026: `doc/src/week3/week3.do.txt` and `Latexfiles/exercisesweek3.tex` in the course repository

## Files

| File | Content |
|---|---|
| `week3.tex` | Beamer slides, the source of everything else |
| `week3.pdf` | The compiled slides |
| `week3.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week3.tex`, never edited by hand |
| `figures/` | Figures made by the code of the notebook (binary entropy, entanglement entropy) |

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week3 --execute
    cd week3 && pdflatex week3 && pdflatex week3
