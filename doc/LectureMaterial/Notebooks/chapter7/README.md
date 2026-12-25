# Chapter 7 notebooks

The main notebook combines `chapter7.tex`, `lipkin_comparison.tex`, `ring_comparison.tex`, the course abstract and the chapter programs. Each laboratory below stands alone. Use a separate kernel for each notebook.

| Laboratory | Section | Question |
|---|---|---|
| pairing_comparison.ipynb | 7.5.3 | How many preparations go into training, scanning and readout? |
| lipkin_comparison.ipynb | 7.5.4 | Which symmetries survive a change of path or time step? |
| heisenberg_comparison.ipynb | 7.5.5 | How reliably can we join two dimers? |
| hubbard_comparison.ipynb | 7.5.5 | Why does the same schedule fail for electrons? |

The earlier filter examples can use known eigenvalues. In these labs an exact solution is available to score the energy reported in each trial. The simulations include shot noise and assume ideal gates.

## Regeneration

From this directory, with Jupyter, nbformat, NumPy and Matplotlib installed, the following commands replace each notebook with a fresh copy and execute it. Keep the course directory structure intact.

```sh
P=../../BookPrograms
python3 "$P/tex_to_notebook.py" .. 7
python3 "$P/chapter7/make_pairing_notebook.py" > pairing_comparison.ipynb
python3 "$P/chapter7/make_lipkin_notebook.py" > lipkin_comparison.ipynb
python3 "$P/chapter7/make_ring_notebooks.py" .
for n in chapter7.ipynb *_comparison.ipynb
do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 "$n"
done
```
