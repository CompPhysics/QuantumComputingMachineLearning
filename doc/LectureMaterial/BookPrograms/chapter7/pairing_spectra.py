"""Finite-shot spectroscopy for the pairing comparison in Chapter 7.

The estimators use only ancilla measurements simulated from powers of a
single product-formula step. No exact energy, eigenvector or overlap is
used to locate the peak, set a phase, or keep/discard a measurement.
"""
if __package__:
    from . import pairing_dynamics as dynamics
    from .energy_benchmark import DT, TAU, SUBSTEPS, PERIOD, Spectroscopy, positive
else:
    import pairing_dynamics as dynamics
    from energy_benchmark import DT, TAU, SUBSTEPS, PERIOD, Spectroscopy, positive

# The six diagonal entries are 1, 3, 5, 5, 7, 9 and the row radius is 2.
# Bound the spectrum by [-1, 11] and the ground energy by [-1, 1].
LOW, HIGH = -1., 1.
CENTER = 5.
protocol = Spectroscopy(dynamics, midpoint=0., center=CENTER)
time_states = protocol.time_states
time_series = protocol.time_series
clock = protocol.clock
qpe = protocol.qpe
