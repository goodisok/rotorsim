"""
rotorsim.core — Core simulation data structures and algorithms.

Modules
-------
state       : SimState dataclass (pos, vel, quat, omega).
integration : ODE step functions (Euler, Midpoint, RK4).
layout      : Motor position computation from geometry.
"""

from rotorsim.core.state import SimState
from rotorsim.core.integration import euler_step, midpoint_step, rk4_step
from rotorsim.core.layout import compute_motor_positions

__all__ = [
    "SimState",
    "euler_step",
    "midpoint_step",
    "rk4_step",
    "compute_motor_positions",
]
