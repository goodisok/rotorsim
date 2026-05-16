"""StateLogger — non-intrusive simulation state history recorder.

Records SimState snapshots at each call (optionally decimated) and exports
them as numpy arrays for analysis and plotting.

Usage
-----
>>> logger = StateLogger(decimation=10)
>>> for _ in range(1000):
...     sim.step(omegas, directions)
...     logger.record(sim.t, sim.state)
>>> t, pos, vel, quat, omega = logger.to_arrays()
>>> plt.plot(t, pos[:, 2])  # altitude vs time
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rotorsim.core.state import SimState


class StateLogger:
    """Append-only state history recorder with optional decimation.

    Parameters
    ----------
    decimation : int, optional
        Record only every N-th call. Default 1 (record every call).

    Attributes
    ----------
    decimation : int
        Decimation factor (read-only).

    Examples
    --------
    >>> logger = StateLogger(decimation=100)
    >>> logger.record(0.0, sim.state)
    >>> t, pos, vel, quat, omega = logger.to_arrays()
    """

    def __init__(self, decimation: int = 1) -> None:
        self._decimation = max(1, int(decimation))
        self._call_count = 0
        # Lists for in-order appending — convert to arrays on export
        self._t: list[float] = []
        self._pos: list[NDArray] = []
        self._vel: list[NDArray] = []
        self._quat: list[NDArray] = []
        self._omega: list[NDArray] = []

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def decimation(self) -> int:
        return self._decimation

    # ── Record ────────────────────────────────────────────────────────────

    def record(self, t: float, state: SimState) -> None:
        """Record a state snapshot if the decimation gate allows it.

        Parameters
        ----------
        t : float
            Simulation time (s).
        state : SimState
            Current 6DOF state to record.
        """
        self._call_count += 1
        if self._call_count % self._decimation != 0:
            return

        self._t.append(t)
        self._pos.append(state.pos.copy())
        self._vel.append(state.vel.copy())
        self._quat.append(state.quat.copy())
        self._omega.append(state.omega.copy())

    # ── Export ────────────────────────────────────────────────────────────

    def to_arrays(self) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray] | None:
        """Export recorded history as numpy arrays.

        Returns
        -------
        tuple of (t, pos, vel, quat, omega) or None
            t: (N,) — time (s)
            pos: (N, 3) — world-frame position (m)
            vel: (N, 3) — world-frame velocity (m/s)
            quat: (N, 4) — body→world quaternion [w,x,y,z]
            omega: (N, 3) — body-frame angular velocity (rad/s)
            Returns None if no data recorded.
        """
        if not self._t:
            return None

        return (
            np.array(self._t, dtype=float),
            np.array(self._pos, dtype=float),
            np.array(self._vel, dtype=float),
            np.array(self._quat, dtype=float),
            np.array(self._omega, dtype=float),
        )

    # ── Reset ─────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all recorded history."""
        self._call_count = 0
        self._t.clear()
        self._pos.clear()
        self._vel.clear()
        self._quat.clear()
        self._omega.clear()

    # ── Dunder ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        """Number of recorded states."""
        return len(self._t)
