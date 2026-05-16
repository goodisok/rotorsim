"""Quadratic air-drag force model: F_drag = -½·ρ·Cd·A·||v||·v.

The drag force acts in the world frame and depends on world-frame
velocity. This is the standard engineering drag model suitable for
multirotor UAVs operating at low Mach numbers (~Mach 0.05).

Usage
-----
>>> from rotorsim.forces.drag import drag_force_world
>>> vel = np.array([10.0, 0.0, 0.0])
>>> F = drag_force_world(vel, cd=0.5, area=0.1)
>>> F  # opposes velocity, ~30.6 N
array([-30.625, 0., 0.])
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def drag_force_world(
    vel: NDArray,
    rho: float = 1.225,
    cd: float = 0.5,
    area: float = 0.1,
) -> NDArray:
    """Compute quadratic drag force in world frame.

    F_drag = -½·ρ·C_d·A·||v||·v

    The force is exactly opposite to velocity direction and magnitude
    scales with the square of speed (linear in dynamic pressure).

    Parameters
    ----------
    vel : ndarray (3,)
        World-frame velocity vector (m/s).
    rho : float
        Air density (kg/m³). Default 1.225 (ISA sea level).
    cd : float
        Drag coefficient (dimensionless). Typical quadcopter: 0.3–1.0.
    area : float
        Reference area (m²), typically cross-sectional area in flow direction.
        For quadcopters ~0.05–0.15 m².

    Returns
    -------
    ndarray (3,)
        Drag force vector (N) in world frame.
    """
    vel = np.asarray(vel, dtype=float)
    speed = np.linalg.norm(vel)

    # Quadratic drag: F = -k * ||v|| * v
    k = 0.5 * rho * cd * area
    return -k * speed * vel
