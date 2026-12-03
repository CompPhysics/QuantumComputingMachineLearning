# Week 1, Thursday January 21, 2027

**Overview of first week, Basic Notions of Quantum Mechanics**

## Semester plan

Topics in `README.md` of the course repository:

- Definitions, Linear Algebra reminder, Hilbert Space, Operators on Hilbert Spaces, Composite Systems
  - Definitions
  - Mathematical notation, Hilbert spaces and operators
  - Description of Quantum Systems and one-qubit systems 
  - States in Hilbert Space, pure and mixed states
  - *Reading recommendation*: Scherer chapter 2 and/or Hidary chapter 12

## Material

- Lecture notes: Chapter 1; Sections 2.1 and 2.2.1-2.2.5; Appendix A, Sections A.2-A.4 (installing Qiskit and the QDK, first gates); Appendix B.2
- Material of spring 2026: `doc/src/week1/week1.do.txt` in the course repository

## Files

| File | Content |
|---|---|
| `week1.tex` | Beamer slides, the source of everything else |
| `week1.pdf` | The compiled slides |
| `week1.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week1.tex`, never edited by hand |
| `figures/` | Figures made by the code of the notebook and the drawings rendered for it |

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week1 --execute
    cd week1 && pdflatex week1 && pdflatex week1
