"""
config.py — Dataclass + YAML loader for multirotor physical parameters.

RotorConfig is the single source of truth for all physical constants:
mass, inertia, geometry, motor coefficients, gravity, and integration
settings.

Usage
-----
>>> from rotorsim.io.config import load_config
>>> cfg = load_config("quad_x.yaml")
>>> print(f"Mass: {cfg.mass} kg,  arm: {cfg.arm_length} m")

YAML schema
-----------
See examples/configs/quad_x.yaml for the full schema.
Units: SI (m, kg, s, rad, N, Nm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray
import yaml


# ── Inertia Config ───────────────────────────────────────────────────────────

@dataclass
class InertiaConfig:
    """
    Full symmetric 3×3 inertia tensor about the center of mass.

    Supports both diagonal (axisymmetric) and off-diagonal
    (products of inertia) terms for asymmetric airframes.

    Attributes
    ----------
    Ixx : float
        Roll moment of inertia (kg·m²).
    Iyy : float
        Pitch moment of inertia (kg·m²).
    Izz : float
        Yaw moment of inertia (kg·m²).
    Ixy : float
        Product of inertia (kg·m²). Nonzero for asymmetric mass distribution.
    Ixz : float
        Product of inertia (kg·m²).
    Iyz : float
        Product of inertia (kg·m²).
    """

    Ixx: float = 0.03
    Iyy: float = 0.03
    Izz: float = 0.06
    Ixy: float = 0.0
    Ixz: float = 0.0
    Iyz: float = 0.0

    def as_diagonal(self) -> NDArray:
        """Return a 3×3 diagonal matrix (ignores off-diagonal terms).

        Maintained for backward compatibility; prefer ``as_matrix()``
        for full tensor support.
        """
        return np.array([
            [self.Ixx, 0.0, 0.0],
            [0.0, self.Iyy, 0.0],
            [0.0, 0.0, self.Izz],
        ])

    def as_matrix(self) -> NDArray:
        """Return the full 3×3 symmetric inertia tensor."""
        return np.array([
            [self.Ixx, self.Ixy, self.Ixz],
            [self.Ixy, self.Iyy, self.Iyz],
            [self.Ixz, self.Iyz, self.Izz],
        ])

    def inv(self) -> NDArray:
        """Return the inverse of the full inertia tensor I⁻¹."""
        return np.linalg.inv(self.as_matrix())


# ── RotorConfig ──────────────────────────────────────────────────────────────

@dataclass
class RotorConfig:
    """
    Complete physical model parameters for a multirotor UAV.

    All values use SI units unless otherwise noted.
    """

    # ── Rigid body ───────────────────────────────────────────────
    mass: float = 1.5
    """Total vehicle mass (kg)."""

    inertia: InertiaConfig = field(default_factory=InertiaConfig)
    """Diagonal inertia tensor about CoM."""

    # ── Layout / Geometry ────────────────────────────────────────
    arm_length: float = 0.255
    """Motor-to-CoM horizontal distance (m)."""

    arm_angle: float = np.deg2rad(45.0)
    """Angle (rad) of first arm from +x body axis."""

    motor_count: int = 4
    """Number of motors."""

    # ── Motor / Propulsion constants (L1: constant k_f, k_m) ────
    kf: float = 8.54858e-6
    """Thrust coefficient: T = k_f * ω²  (N·s²/rad²)."""

    km: float = 1.6e-7
    """Torque coefficient: τ = k_m * ω²  (Nm·s²/rad²)."""

    motor_tau: float = 0.02
    """Motor time constant for first-order dynamics (s)."""

    motor_min_rpm: float = 100.0
    motor_max_rpm: float = 1100.0

    # ── Environment ─────────────────────────────────────────────
    g: float = 9.80665
    """Gravitational acceleration (m/s²)."""

    rho: float = 1.225
    """Air density (kg/m³), ISA sea level."""

    cd: float = 0.5
    """Body drag coefficient (dimensionless)."""

    body_area: float = 0.1
    """Reference area for drag (m²), typically cross-section."""

    # ── Integration ─────────────────────────────────────────────
    method: str = "rk4"
    """Integration method: 'rk4', 'euler', or 'midpoint'."""

    dt: float = 0.001
    """Simulation time step (s)."""


# ── YAML loader ──────────────────────────────────────────────────────────────

def load_config(path: str) -> RotorConfig:
    """
    Load a multirotor configuration from a YAML file.

    Parameters
    ----------
    path : str
        Path to a YAML configuration file (see examples/configs/).

    Returns
    -------
    RotorConfig
        Fully populated configuration object.

    Raises
    ------
    FileNotFoundError
        If the YAML file does not exist.
    yaml.YAMLError
        If the YAML is malformed.
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    # ── Inertia ────────────────────────────────────────────────
    inertia_raw = raw.get("rigid_body", {}).get("inertia", {})
    inertia = InertiaConfig(
        Ixx=inertia_raw.get("Ixx", 0.03),
        Iyy=inertia_raw.get("Iyy", 0.03),
        Izz=inertia_raw.get("Izz", 0.06),
        Ixy=inertia_raw.get("Ixy", 0.0),
        Ixz=inertia_raw.get("Ixz", 0.0),
        Iyz=inertia_raw.get("Iyz", 0.0),
    )

    # ── Layout ─────────────────────────────────────────────────
    layout = raw.get("layout", {})
    arm_angle_raw = layout.get("arm_angle", 45.0)

    # ── Motor ──────────────────────────────────────────────────
    motor = raw.get("motor", {})
    integration = raw.get("integration", {})

    return RotorConfig(
        mass=float(raw.get("rigid_body", {}).get("mass", 1.5)),
        inertia=inertia,
        arm_length=float(layout.get("arm_length", 0.255)),
        arm_angle=np.deg2rad(float(arm_angle_raw)),
        motor_count=int(motor.get("count", 4)),
        kf=float(motor.get("kf", 8.54858e-6)),
        km=float(motor.get("km", 1.6e-7)),
        motor_tau=float(motor.get("tau", 0.02)),
        motor_min_rpm=float(motor.get("min_rpm", 100)),
        motor_max_rpm=float(motor.get("max_rpm", 1100)),
        g=float(raw.get("gravity", {}).get("g", 9.80665)),
        rho=float(raw.get("environment", {}).get("rho", 1.225)),
        cd=float(raw.get("drag", {}).get("cd", 0.5)),
        body_area=float(raw.get("drag", {}).get("body_area", 0.1)),
        method=str(integration.get("method", "rk4")),
        dt=float(integration.get("dt", 0.001)),
    )
