"""Motor dynamics — first-order low-pass model for motor speed response.

Real motors don't change speed instantly. This module models the first-order
lag τ·dω/dt + ω = ω_cmd, solved analytically per timestep.

Usage
-----
>>> dyn = MotorDynamics(tau=0.02, dt=0.001)
>>> omega = 0.0
>>> for _ in range(100):
...     omega = dyn.update(omega, 800.0)  # target 800 rad/s
>>> print(f"{omega:.1f} rad/s")
"""

from __future__ import annotations

import numpy as np


class MotorDynamics:
    """First-order motor lag model.

    Discretized via exact solution to τ·dω/dt + ω = ω_cmd:
        ω(t+dt) = ω_cmd + (ω(t) - ω_cmd) · e^(-dt/τ)

    This is more accurate than forward Euler (which can overshoot for
    large dt/τ ratios) and matches the continuous-step response exactly
    at t = n·dt.

    Parameters
    ----------
    tau : float
        Motor time constant (s). Must be > 0.
    dt : float
        Simulation timestep (s). Must be > 0.

    Attributes
    ----------
    tau : float
        Time constant (read-only).
    dt : float
        Timestep (read-only).
    omega : float
        Current motor speed (rad/s), updated by update().
    """

    def __init__(self, tau: float, dt: float) -> None:
        if tau <= 0:
            raise ValueError(f"tau must be > 0, got {tau}")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")

        self._tau = tau
        self._dt = dt
        # Precompute decay factor for the exact discrete update
        self._alpha = np.exp(-dt / tau)
        self._omega = 0.0

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def tau(self) -> float:
        return self._tau

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def omega(self) -> float:
        return self._omega

    # ── Update ────────────────────────────────────────────────────────────

    def update(self, omega: float, omega_cmd: float) -> float:
        """Advance motor speed by one timestep.

        Parameters
        ----------
        omega : float
            Current motor speed (rad/s).
        omega_cmd : float
            Commanded motor speed (rad/s). Negative values are clamped to 0.

        Returns
        -------
        float
            New motor speed after one timestep (rad/s).
        """
        omega_cmd = max(0.0, omega_cmd)
        omega = max(0.0, omega)
        # Exact solution: ω_{k+1} = ω_cmd + (ω_k - ω_cmd) · e^(-dt/τ)
        self._omega = omega_cmd + (omega - omega_cmd) * self._alpha
        return self._omega

    # ── Reset ─────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset motor speed to zero."""
        self._omega = 0.0
