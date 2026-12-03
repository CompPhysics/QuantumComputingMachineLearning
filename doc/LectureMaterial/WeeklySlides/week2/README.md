# Week 2, Thursday January 28, 2027

**Composite Systems and Tensor Products**

## Semester plan

Topics in `README.md` of the course repository:

- Spectral decomposition and measurements
- Density matrices
- Entanglement, pure and mixed states
- *Reading recommendation*: Scherer chapter 2 and sections 3.1-3.3. Hundt, Quantum Computing for Programmers, chapter 2.1-2.5. Hundt's text is relevant for the programming part where we build from scratch the ingredients we will need.

## Material

- Lecture notes: Sections 2.2.6, 2.3, 2.4, 2.5.1 and 2.6.1-2.6.3
- Material of spring 2026: `doc/src/week2/week2.do.txt` in the course repository

## Files

| File | Content |
|---|---|
| `week2.tex` | Beamer slides, the source of everything else |
| `week2.pdf` | The compiled slides |
| `week2.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week2.tex`, never edited by hand |
| `figures/` | Figures made by the code of the notebook and the drawings rendered for it |

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week2 --execute
    cd week2 && pdflatex week2 && pdflatex week2
