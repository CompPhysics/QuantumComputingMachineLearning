# Chapter 15 experiment

Return to the source from Chapter 1. Vary the admixture of 00 and compare one measurement setting with a split budget. The calculation checks the exact density matrix and the root mean squared errors against 20,000 trials per budget. For a general source the equality of the XX and YY expectations also needs verification.

Run `python3 assumption_check.py` here with NumPy and Matplotlib installed. The script uses `../common/bookplot.py` and writes `assumption_check.pdf` and `assumption_check.png` in `../../BookFigures/chapter15/`.

## A common encoder for Lipkin ground states

Open the [standalone laboratory](../../Notebooks/chapter15/dmrg_autoencoder.ipynb) or run `python3 dmrg_encoder.py` to reproduce the second figure. Keep the
program folders for Chapters 3 and 12 alongside this one. Chapter 3 supplies
the DMRG solver and Chapter 12 supplies the unchanged states, split and
staircase construction. The 26 training states alone determine the gates.
`compare(4, latent=2)` fits to bond-cap-four states. Set the cap to `None`
for the exact control. `fit` measures rejection of the original fitting
inputs. `train` measures rejection of exact states at the same couplings.
Use `validation` to choose between two and four latent directions before
examining `gap` and `extra`. All probabilities are evaluated without
shot noise or device noise. Reconstructing dense columns limits this
check to small systems.
