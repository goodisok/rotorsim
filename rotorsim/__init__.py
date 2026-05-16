"""
rotorsim — Open-source multirotor flight dynamics library.

rotorsim computes 6-DOF rigid-body dynamics for multirotor UAVs.
It models gravity, rotor thrust/torque, body drag, motor dynamics,
and arbitrary rotor layouts (quad X, quad +, hex, coaxial, custom).

Quick example::

    from rotorsim import SimState, load_config
    from rotorsim.core import rk4_step

    cfg = load_config("quad_x.yaml")
    state = SimState()
    # ... integrate forward with rk4_step ...

Layered architecture:
  L1 (MVP): constant kf/km rotor + plate drag + RK4 — 1000 Hz real-time
  L2: BEMT rotor, wind, ground effect, battery
  L3: Prandtl CFD surrogate injection for rotor-rotor interference

References
----------
- Stevens & Lewis, "Aircraft Control and Simulation", 3rd ed., Wiley, 2016.
- Beard & McLain, "Small Unmanned Aircraft", Princeton, 2012.
- Quan, "Multicopter Design and Control", Springer, 2017.
"""

from rotorsim.core.state import SimState
from rotorsim.io.config import RotorConfig, InertiaConfig, load_config

__version__ = "0.1.0"

__all__ = [
    "SimState",
    "RotorConfig",
    "InertiaConfig",
    "load_config",
]
