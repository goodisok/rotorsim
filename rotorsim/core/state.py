"""
state.py — SimState dataclass: position, velocity, attitude, and angular velocity.

The SimState holds the complete 6-DOF rigid-body state of a multirotor
at a single instant in time. All vector quantities use numpy arrays for
efficient numerical operations and direct compatibility with scipy.integrate
solvers.

Coordinate conventions
----------------------
- pos   : world frame [x, y, z] (m).  NED-style: +z is up for convenience.
- vel   : world frame [vx, vy, vz] (m/s).
- quat  : attitude quaternion [w, x, y, z] (scalar-first, Hamiltonian).
          Represents the body-to-world rotation (converts body-frame
          vectors to world frame).
- omega : body-frame angular velocity [p, q, r] (rad/s).
          p = roll rate, q = pitch rate, r = yaw rate.

Fields
------
pos : ndarray (3,)
    World-frame position [x, y, z] in meters.
vel : ndarray (3,)
    World-frame velocity [vx, vy, vz] in m/s.
quat : ndarray (4,)
    Attitude quaternion [w, x, y, z]. Always normalized to unit length.
omega : ndarray (3,)
    Body-frame angular velocity [p, q, r] in rad/s.

Notes
-----
The quaternion is normalized on construction via __post_init__.
Use copy() to obtain an independent clone (deep copies of all arrays).
"""

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray


def _identity_quat() -> NDArray:
    return np.array([1.0, 0.0, 0.0, 0.0])


def _zero_vec() -> NDArray:
    return np.zeros(3)


@dataclass(slots=True)
class SimState:
    """Full 6-DOF rigid-body state of a multirotor."""

    pos: NDArray = field(default_factory=_zero_vec)
    vel: NDArray = field(default_factory=_zero_vec)
    quat: NDArray = field(default_factory=_identity_quat)
    omega: NDArray = field(default_factory=_zero_vec)

    def __post_init__(self):
        """Normalize quaternion on construction."""
        n2 = float(np.dot(self.quat, self.quat))
        if abs(n2 - 1.0) > 1e-15:
            self.quat = self.quat / np.sqrt(n2)

    # ── Serialization ──────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, float]:
        """
        Export state as a flat dictionary of scalar floats.

        Useful for CSV logging, JSON serialization, or pandas DataFrame
        construction.

        Returns
        -------
        dict[str, float]
            Dictionary with keys: pos_x, pos_y, pos_z, vel_x, vel_y, vel_z,
            quat_w, quat_x, quat_y, quat_z, omega_p, omega_q, omega_r.
        """
        return {
            "pos_x": float(self.pos[0]),
            "pos_y": float(self.pos[1]),
            "pos_z": float(self.pos[2]),
            "vel_x": float(self.vel[0]),
            "vel_y": float(self.vel[1]),
            "vel_z": float(self.vel[2]),
            "quat_w": float(self.quat[0]),
            "quat_x": float(self.quat[1]),
            "quat_y": float(self.quat[2]),
            "quat_z": float(self.quat[3]),
            "omega_p": float(self.omega[0]),
            "omega_q": float(self.omega[1]),
            "omega_r": float(self.omega[2]),
        }

    def to_numpy(self) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """
        Return state components as numpy arrays.

        Returns
        -------
        pos : ndarray (3,)
        vel : ndarray (3,)
        quat : ndarray (4,)
        omega : ndarray (3,)
        """
        return (
            self.pos.copy(),
            self.vel.copy(),
            self.quat.copy(),
            self.omega.copy(),
        )

    # ── Copy ───────────────────────────────────────────────────────────────

    def copy(self) -> "SimState":
        """
        Return a deep copy of this state.

        Modifying the returned state does not affect the original.
        """
        return SimState(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            quat=self.quat.copy(),
            omega=self.omega.copy(),
        )

    # ── Convenience properties ─────────────────────────────────────────────

    @property
    def x(self) -> float:
        return float(self.pos[0])

    @property
    def y(self) -> float:
        return float(self.pos[1])

    @property
    def z(self) -> float:
        return float(self.pos[2])

    @property
    def vx(self) -> float:
        return float(self.vel[0])

    @property
    def vy(self) -> float:
        return float(self.vel[1])

    @property
    def vz(self) -> float:
        return float(self.vel[2])

    @property
    def p(self) -> float:
        """Roll rate (rad/s)."""
        return float(self.omega[0])

    @property
    def q_rate(self) -> float:
        """Pitch rate (rad/s) — named q_rate to avoid conflicting with quaternion q."""
        return float(self.omega[1])

    @property
    def r(self) -> float:
        """Yaw rate (rad/s)."""
        return float(self.omega[2])
