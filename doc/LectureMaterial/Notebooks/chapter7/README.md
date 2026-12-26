# Chapter 7 notebooks

The main notebook combines `chapter7.tex`, `lipkin_comparison.tex`, `ring_comparison.tex`, the course abstract and the chapter programs. Each laboratory below stands alone. Use a separate kernel for each notebook.

| Laboratory | Section | Question |
|---|---|---|
| pairing_comparison.ipynb | 7.5.3 | How many preparations go into training, scanning and readout? |
| lipkin_comparison.ipynb | 7.5.4 | Which symmetries survive a change of path or time step? |
| heisenberg_comparison.ipynb | 7.5.5 | How reliably can we join two dimers? |
| hubbard_comparison.ipynb | 7.5.5 | Why does the same schedule fail for electrons? |
| mps_rodeo.ipynb | 7.7.8 | Which input minimizes the cost per accepted copy at fixed fidelity? |

The first four laboratories estimate an energy and use the exact answer to score the trials. They include shot noise and assume ideal gates. The rodeo laboratory supplies a target energy in its main comparison, then checks sensitivity to detuning. Its cost includes unsuccessful attempts.

## Regeneration

From this directory, with Jupyter, nbformat, NumPy and Matplotlib installed, the following commands replace each notebook with a fresh copy and execute it. Keep the course directory structure intact.

```sh
P=../../BookPrograms
python3 "$P/tex_to_notebook.py" .. 7
python3 "$P/chapter7/make_pairing_notebook.py" > pairing_comparison.ipynb
python3 "$P/chapter7/make_lipkin_notebook.py" > lipkin_comparison.ipynb
python3 "$P/chapter7/make_ring_notebooks.py" .
python3 "$P/chapter7/make_mps_rodeo_notebook.py" > mps_rodeo.ipynb
for n in chapter7.ipynb *_comparison.ipynb mps_rodeo.ipynb
do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 "$n"
done
```
