"""
simulator.py — 6DOF rigid-body simulator for multirotor UAVs.

The Simulator class ties together all rotorsim modules into a single
integration loop. Each call to step() advances the multirotor state
by one timestep using the configured integration method.

Usage
-----
>>> cfg = RotorConfig(mass=1.5, arm_length=0.255, ...)
>>> sim = Simulator(cfg)
>>> omegas = np.array([600.0, 600.0, 600.0, 600.0])
>>> directions = np.array([1, -1, 1, -1])
>>> for _ in range(1000):
...     sim.step(omegas, directions)
>>> print(f"Altitude: {sim.state.z:.2f} m")
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rotorsim.core.state import SimState
from rotorsim.core.layout import compute_motor_positions
from rotorsim.core.integration import euler_step, midpoint_step, rk4_step
from rotorsim.io.config import RotorConfig
from rotorsim.math.quaternion import quat_mul, quat_conj
from rotorsim.propulsion import compute_propulsion
from rotorsim.forces.drag import drag_force_world


class Simulator:
    """6DOF rigid-body simulator for multirotor UAVs.

    Parameters
    ----------
    config : RotorConfig
        Physical model parameters (mass, geometry, motor coeffs, etc.).
    initial_state : SimState, optional
        Initial state. Defaults to origin with identity attitude and
        zero velocity.

    Attributes
    ----------
    dt : float
        Simulation timestep (s).
    t : float
        Elapsed simulation time (s).
    state : SimState
        Current 6DOF state.
    mass : float
        Vehicle mass (kg).
    motor_count : int
        Number of motors.
    """

    def __init__(
        self,
        config: RotorConfig,
        initial_state: SimState | None = None,
    ) -> None:
        self._cfg = config

        # Time
        self.dt: float = config.dt
        self.t: float = 0.0

        # Physical parameters
        self._mass = config.mass
        self._I = config.inertia.as_matrix()
        self._I_inv = config.inertia.inv()
        self._g = config.g
        self._kf = config.kf
        self._km = config.km
        self._rho = config.rho
        self._cd = config.cd
        self._body_area = config.body_area

        # Geometry (precompute motor positions)
        self._motor_positions = compute_motor_positions(
            config.arm_length, config.arm_angle, config.motor_count
        )
        self._motor_count = config.motor_count

        # Integration dispatch
        self._integrator = _integrator_map(config.method)

        # State
        self.state: SimState = (
            initial_state.copy() if initial_state else SimState()
        )

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def mass(self) -> float:
        return self._mass

    @property
    def motor_count(self) -> int:
        return self._motor_count

    # ── Step ──────────────────────────────────────────────────────────────

    def step(self, omegas: NDArray, directions: NDArray) -> None:
        """Advance the simulation by one timestep.

        Parameters
        ----------
        omegas : ndarray (n_motors,)
            Motor angular velocities (rad/s).
        directions : ndarray (n_motors,)
            Motor rotation directions (+1 CCW, -1 CW).

        Raises
        ------
        ValueError
            If omegas or directions have wrong length.
        """
        omegas = np.asarray(omegas, dtype=float)
        directions = np.asarray(directions, dtype=float)

        if len(omegas) != self._motor_count:
            raise ValueError(
                f"Expected {self._motor_count} motor omegas, got {len(omegas)}"
            )
        if len(directions) != self._motor_count:
            raise ValueError(
                f"Expected {self._motor_count} directions, got {len(directions)}"
            )

        # Compute propulsion forces once — they're constant for the entire step
        # (motor omegas don't change during one 0.001s integration step)
        thrust_b, torque_b = compute_propulsion(
            omegas, self._motor_positions, self._kf, self._km, directions
        )

        # Closure: bind constant forces into the ODE right-hand side
        # so the integrator can call it 4× for RK4 with intermediate states
        def rhs(t: float, y: NDArray) -> NDArray:
            return self._ode_rhs(y, thrust_b, torque_b)

        # Pack current state → vector
        y0 = self._state_to_vector()

        # Integrate
        y1 = self._integrator(rhs, self.t, y0, self.dt)

        # Unpack back to state
        self._vector_to_state(y1)

        self.t += self.dt

    # ── Internal: state ↔ vector ──────────────────────────────────────────

    def _state_to_vector(self) -> NDArray:
        """Pack SimState into a flat (13,) vector for the ODE solver."""
        s = self.state
        return np.concatenate([s.pos, s.vel, s.quat, s.omega])

    def _vector_to_state(self, y: NDArray) -> None:
        """Unpack a (13,) vector back into self.state."""
        self.state = SimState(
            pos=y[0:3].copy(),
            vel=y[3:6].copy(),
            quat=y[6:10].copy(),
            omega=y[10:13].copy(),
        )

    # ── ODE right-hand side ───────────────────────────────────────────────

    def _ode_rhs(
        self,
        y: NDArray,
        thrust_b: NDArray,
        torque_b: NDArray,
    ) -> NDArray:
        """Compute dy/dt for the 6DOF equations of motion.

        State vector y (13,):
          y[0:3]   = pos     (world frame)
          y[3:6]   = vel     (world frame)
          y[6:10]  = quat    (body→world)
          y[10:13] = omega   (body frame)

        Parameters
        ----------
        y : ndarray (13,)
            Current state vector.
        thrust_b : ndarray (3,)
            Total thrust force in body frame (constant for this step).
        torque_b : ndarray (3,)
            Total torque in body frame (constant for this step).

        Returns
        -------
        dydt : ndarray (13,)
            Derivatives [pos_dot, vel_dot, quat_dot, omega_dot].
        """
        pos = y[0:3]
        vel = y[3:6]
        q = y[6:10]
        omega = y[10:13]

        # ── Force transformation: body → world ────────────────────────
        q_conj = quat_conj(q)

        # Gravity in body frame: q_conj rotates world→body
        g_world = np.array([0.0, 0.0, -self._g])
        g_body = _quat_rotate_vec(q_conj, g_world)

        # Total body-frame force (thrust + gravity)
        F_body = thrust_b + g_body * self._mass

        # Transform to world frame: q rotates body→world
        F_world = _quat_rotate_vec(q, F_body)

        # ── Translational EOM (world frame) ────────────────────────────
        pos_dot = vel

        # Drag force in world frame (quadratic, depends on instantaneous vel)
        F_drag = drag_force_world(vel, self._rho, self._cd, self._body_area)

        vel_dot = (F_world + F_drag) / self._mass

        # ── Rotational EOM (body frame) ────────────────────────────────
        # Euler's equation: I·ω_dot + ω × (I·ω) = τ
        # →  ω_dot = I⁻¹·(τ - ω × (I·ω))
        I_omega = self._I @ omega
        gyro = np.cross(omega, I_omega)
        omega_dot = self._I_inv @ (torque_b - gyro)

        # ── Quaternion EOM ─────────────────────────────────────────────
        # q_dot = 0.5 * q ⊗ [0, ω]
        omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
        q_dot = 0.5 * quat_mul(q, omega_quat)

        return np.concatenate([pos_dot, vel_dot, q_dot, omega_dot])


# ── Helpers ──────────────────────────────────────────────────────────────────

def _integrator_map(method: str):
    """Map method name → integration function."""
    methods = {
        "euler": euler_step,
        "midpoint": midpoint_step,
        "rk4": rk4_step,
    }
    if method not in methods:
        raise ValueError(
            f"Unknown integration method '{method}'. "
            f"Choose from: {list(methods.keys())}"
        )
    return methods[method]


def _quat_rotate_vec(q: NDArray, v: NDArray) -> NDArray:
    """Rotate vector v by quaternion q: q * [0, v] * q_conj."""
    vq = np.array([0.0, v[0], v[1], v[2]])
    result = quat_mul(quat_mul(q, vq), quat_conj(q))
    return result[1:4]
