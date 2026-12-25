# Chapter 14 · Reinforcement learning and quantum reinforcement learning

Run both programs from this directory, or run all cells in the chapter notebook. The simulator requires NumPy. The figure also uses Matplotlib through `../common/bookplot.py`. All experiments run locally on the CPU.

```sh
python3 pulse_control.py
python3 validate_pulse.py
```

| Program | Result |
|---|---|
| `pulse_control.py` | Bellman optimum, all 64 fixed command strings, Q-learning, measured policy and matching classical sampler. Recreates the chapter table and `../../BookFigures/chapter14/pulse_control.{pdf,png}` in about two seconds. |
| `validate_pulse.py` | Eight independent checks. Includes enumeration of applied signs with explicit state vectors, actuator limits, a finite-difference derivative, measured episodes and paired replay. |

## Interpreting the comparison

The actuator makes an independent sign error with probability 0.15. Its report identifies the sign actually applied. The target is measured only at the end of six pulses. The controller sees no probability or state vector. Evaluation by exact backward induction is separate from training.

The seed is 5419, with independent streams for Q-learning, policy optimization and the two test sets. The classical sine policy replays the policy stream to check its equality with the circuit. Those paired rows are one experiment expressed in two ways. Uncertainty is the standard error across 100 trained policies and their fresh test sets. In each run, each method receives 4,096 training episodes followed by 512 test episodes. The measured policy adds 27,648 policy-qubit preparations and measurements. The target simulator uses ideal rotations interrupted only by the specified actuator errors.

## Varying the observation budget

```python
from pulse_control import bellman, open_loop

for p in (0.0, 0.05, 0.15, 0.30, 0.50):
    feedback = bellman(flip=p)
    fixed = open_loop(flip=p)[1].max()
    print(p, feedback, fixed, feedback - fixed)
```

These functions change the actuator error during planning. To rerun the full learning experiment at a different error rate, change `FLIP` at the top of `pulse_control.py` and start the script again. The fixed-string and feedback optima coincide when every pulse is ideal and when the applied sign is a fair coin.
