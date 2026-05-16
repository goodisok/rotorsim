"""
layout.py — Motor position computation from multirotor geometry.

Computes body-frame motor positions given arm length, arm angle,
and motor count. Supports quadrotor, hexarotor, and octocopter
configurations.

Default (quad_x): arm_angle = 45° means first motor is at 45°
from the +x body axis going counterclockwise (when viewed from
above, NED convention).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_motor_positions(
    arm_length: float,
    arm_angle: float,
    motor_count: int = 4,
) -> NDArray:
    """
    Compute body-frame positions for each motor.

    Motors are evenly distributed in a circle of radius `arm_length`
    about the origin (CoM), all at z=0 (planar arrangement).

    The first motor is placed at angle `arm_angle` (rad) from the
    +x body axis, measured counterclockwise (right-hand rule, +z up).

    Parameters
    ----------
    arm_length : float
        Distance from CoM to each motor (m).
    arm_angle : float
        Angle of first motor from +x axis (rad).
    motor_count : int
        Number of motors (default 4).

    Returns
    -------
    ndarray, shape (motor_count, 3)
        Array of [x, y, z] positions in body frame.

    Raises
    ------
    ValueError
        If motor_count < 2.
    """
    if motor_count < 2:
        raise ValueError(f"motor_count must be >= 2, got {motor_count}")

    # Motor i at angle: arm_angle + i * 2π / motor_count
    angles = arm_angle + np.arange(motor_count) * (2.0 * np.pi / motor_count)

    positions = np.zeros((motor_count, 3))
    positions[:, 0] = arm_length * np.cos(angles)  # x
    positions[:, 1] = arm_length * np.sin(angles)  # y
    # z = 0 for planar multirotors

    return positions
