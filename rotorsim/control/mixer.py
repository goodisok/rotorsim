"""Control mixer — map normalized commands to per-motor angular velocities.

QuadXMixer implements the standard quad-X mixing matrix that distributes
throttle, roll, pitch, and yaw commands across 4 motors.

Usage
-----
>>> cfg = RotorConfig(mass=1.5, arm_length=0.255, ...)
>>> mixer = QuadXMixer(cfg)
>>> omegas = mixer.mix(throttle=1.0, roll=0.1, pitch=-0.05, yaw=0.02)
>>> # omegas is (4,) array of motor speeds in rad/s
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rotorsim.io.config import RotorConfig


class QuadXMixer:
    """Quad-X control mixer: [T, τ_x, τ_y, τ_z] → motor omegas.

    For quad-X geometry with arm_angle = 45°:
        - Motors 0,2 are CW  (+1 yaw direction)
        - Motors 1,3 are CCW (-1 yaw direction)

    The mixer allocates ω² deltas symmetrically across the 4 motors,
    preserving total Σ ω² (thrust budget is redistributed, not changed).

    Mixing matrix M (3 columns: roll, pitch, yaw; 4 rows: motors):
        M = [[+1, -1, +1],    # motor 0: +roll, -pitch, +yaw
             [+1, +1, -1],    # motor 1: +roll, +pitch, -yaw
             [-1, +1, +1],    # motor 2: -roll, +pitch, +yaw
             [-1, -1, -1]]    # motor 3: -roll, -pitch, -yaw

    ω²_i = base_sq + M_i · [roll, pitch, yaw]
    ω_i = sqrt(max(0, ω²_i))

    Each column of M sums to zero, so Σ ω²_i = 4·base_sq regardless of
    roll/pitch/yaw commands. This guarantees thrust preservation during
    attitude control.

    Parameters
    ----------
    config : RotorConfig
        Physical model parameters. Must have motor_count == 4.
    """

    def __init__(self, config: RotorConfig) -> None:
        if config.motor_count != 4:
            raise ValueError(
                f"QuadXMixer requires 4 motors, got {config.motor_count}"
            )

        self._hover_omega = np.sqrt(config.mass * config.g / (4 * config.kf))
        self._motor_count = config.motor_count

        # Mixing matrix: each column allocates ω² deltas across 4 motors
        # M[roll]: front motors (0,1) +, rear motors (2,3) -
        # M[pitch]: left motors (1,2) +, right motors (0,3) -
        # M[yaw]: CW motors (0,2) +, CCW motors (1,3) -
        self._M = np.array([
            [1, -1,  1],   # motor 0: +roll, -pitch, +yaw
            [1,  1, -1],   # motor 1: +roll, +pitch, -yaw
            [-1,  1,  1],  # motor 2: -roll, +pitch, +yaw
            [-1, -1, -1],  # motor 3: -roll, -pitch, -yaw
        ], dtype=float)

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def hover_omega(self) -> float:
        """Hover motor speed (rad/s) — equal for all motors to hover."""
        return self._hover_omega

    @property
    def motor_count(self) -> int:
        return self._motor_count

    # ── Mix ───────────────────────────────────────────────────────────────

    def mix(
        self,
        throttle: float,
        roll: float,
        pitch: float,
        yaw: float,
    ) -> NDArray:
        """Map control commands to per-motor angular velocities.

        Commands are in ω²-space (deltas in (rad/s)²). The mixer preserves
        total Σ ω² across all motors, only redistributing thrust budget.

        Parameters
        ----------
        throttle : float
            Throttle. If > 10, treated as absolute hover omega (rad/s).
            If ≤ 10, treated as normalized [0, 1] throttle fraction.
        roll : float
            Roll command in ω²-space. Positive → front motors up, rear down.
        pitch : float
            Pitch command in ω²-space. Positive → left motors up, right down.
        yaw : float
            Yaw command in ω²-space. Positive → CW motors increase, CCW decrease.

        Returns
        -------
        ndarray (4,)
            Motor angular velocities (rad/s), all ≥ 0.
        """
        # Normalize throttle: > 10 = absolute rad/s, ≤ 10 = fraction
        if throttle > 10.0:
            base_sq = throttle * throttle
        else:
            base_sq = throttle * (self._hover_omega ** 2)

        # Apply mixing: ω²_i = base_sq + M_i · [roll, pitch, yaw]
        cmds = np.array([roll, pitch, yaw], dtype=float)
        omega_sq = np.full(4, base_sq) + self._M @ cmds

        # Clamp to non-negative (avoid sqrt of negative)
        omega_sq = np.maximum(0.0, omega_sq)

        return np.sqrt(omega_sq)
