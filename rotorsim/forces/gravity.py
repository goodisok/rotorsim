"""
gravity.py — Gravitational force in world and body frames.

Simple constant gravity: F_world = [0, 0, -m * g] in NED frame.
For body-frame gravity, the world-frame vector is rotated by the
inverse (conjugate) quaternion.

Notes
-----
The attitude quaternion represents the body-to-world rotation
(applies to body-frame vectors to get world-frame vectors).
To convert a world-frame vector to body frame, we rotate by q
(i.e., quat_rotate(q, v_world)), which is the active rotation
in the same direction as the passive body→world transform.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rotorsim.math.quaternion import quat_rotate


def gravity_force_world(mass: float, g: float = 9.80665) -> NDArray:
    """
    Gravitational force in the world frame.

    In the NED convention, gravity points downward (-z).

    Parameters
    ----------
    mass : float
        Vehicle mass (kg).
    g : float
        Gravitational acceleration (m/s²). Default: standard gravity.

    Returns
    -------
    ndarray (3,)
        Force vector [0, 0, -m*g] in world frame.
    """
    return np.array([0.0, 0.0, -mass * g])


def gravity_force_body(
    quat: NDArray, mass: float, g: float = 9.80665
) -> NDArray:
    """
    Gravitational force expressed in the body frame.

    Parameters
    ----------
    quat : ndarray (4,)
        Attitude quaternion [w, x, y, z] representing body-to-world rotation.
    mass : float
        Vehicle mass (kg).
    g : float
        Gravitational acceleration (m/s²).

    Returns
    -------
    ndarray (3,)
        Force vector in body frame.
    """
    F_world = gravity_force_world(mass, g)
    return quat_rotate(quat, F_world)
