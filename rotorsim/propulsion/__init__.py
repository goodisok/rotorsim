"""
propulsion.py — Motor thrust and torque computation for multirotors.

Computes individual motor thrust/torque from angular velocity using
constant thrust (k_f) and torque (k_m) coefficients. Provides the
combined total wrench (force + torque) from all motors acting on the
rigid body.

All vector quantities are in the body frame.

Theory
------
Thrust:  T_i = k_f · ω_i²            (always along body +z)
Torque:  τ_reaction_i = k_m · ω_i²   (magnitude; direction depends on motor spin)

The reaction torque acts opposite to the motor's rotation direction:
  - CCW-rotating motor (direction = +1): reaction torque along body -z
  - CW-rotating motor  (direction = -1): reaction torque along body +z

Total wrench:
  F_z  = Σ T_i
  τ    = Σ (r_i × [0,0,T_i]) + Σ [0, 0, -direction_i · τ_reaction_i]
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def motor_thrust(omega: float, kf: float) -> float:
    """Thrust from one motor: T = k_f · ω².

    Parameters
    ----------
    omega : float
        Motor angular velocity (rad/s).
    kf : float
        Thrust coefficient (N·s²/rad²).

    Returns
    -------
    float
        Thrust force in newtons.
    """
    return kf * omega * omega


def motor_torque(omega: float, km: float) -> float:
    """Reaction torque magnitude from one motor: τ = k_m · ω².

    This is the scalar magnitude. The direction depends on the motor's
    rotation direction — see `compute_propulsion` for the sign convention.

    Parameters
    ----------
    omega : float
        Motor angular velocity (rad/s).
    km : float
        Torque coefficient (Nm·s²/rad²).

    Returns
    -------
    float
        Torque magnitude in Nm.
    """
    return km * omega * omega


def compute_propulsion(
    omegas: NDArray,
    motor_positions: NDArray,
    kf: float,
    km: float,
    directions: NDArray,
) -> tuple[NDArray, NDArray]:
    """Compute total thrust force and torque from all motors.

    Parameters
    ----------
    omegas : ndarray (n_motors,)
        Motor angular velocities (rad/s).
    motor_positions : ndarray (n_motors, 3)
        Motor positions in the body frame [x, y, z].
    kf : float
        Thrust coefficient (N·s²/rad²).
    km : float
        Torque coefficient (Nm·s²/rad²).
    directions : ndarray (n_motors,)
        Motor rotation directions (+1 for CCW, -1 for CW).

    Returns
    -------
    thrust_body : ndarray (3,)
        Total thrust force in body frame [F_x, F_y, F_z].
        For conventional multirotors, F_x and F_y are zero.
    torque_body : ndarray (3,)
        Total torque in body frame [τ_x, τ_y, τ_z] (Nm).

    Raises
    ------
    ValueError
        If `omegas`, `motor_positions`, and `directions` have
        inconsistent lengths.
    """
    n = len(omegas)
    if motor_positions.shape[0] != n or len(directions) != n:
        raise ValueError(
            f"Array length mismatch: "
            f"omegas ({n}), motor_positions ({motor_positions.shape[0]}), "
            f"directions ({len(directions)})"
        )

    # Per-motor thrust scalars
    thrusts = kf * omegas * omegas  # (n,)

    # Total thrust force in body frame (always along +z for conventional rotors)
    thrust_body = np.array([0.0, 0.0, float(np.sum(thrusts))])

    # ── Torque from thrust forces (r × F) ─────────────────────────────
    # For each motor i: F_i = [0, 0, T_i], r_i = motor_positions[i]
    # τ_thrust_i = r_i × [0, 0, T_i] = [r_y·T_i, -r_x·T_i, 0]
    torque_thrust = np.zeros(3)
    for i in range(n):
        rx, ry, _ = motor_positions[i]
        Ti = thrusts[i]
        torque_thrust[0] += ry * Ti     # τ_x
        torque_thrust[1] += -rx * Ti    # τ_y
        # τ_z from thrust forces is zero (planar rotors, force along z)

    # ── Reaction torque from motor spin ───────────────────────────────
    # τ_reaction_i = [0, 0, -direction_i · km · ω_i²]
    # CCW (+1): reaction torque along -z (negative yaw)
    # CW  (-1): reaction torque along +z (positive yaw)
    reaction_torques_z = -directions * km * omegas * omegas  # (n,)
    torque_reaction = np.array([0.0, 0.0, float(np.sum(reaction_torques_z))])

    torque_body = torque_thrust + torque_reaction

    return thrust_body, torque_body
