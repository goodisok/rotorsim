"""Tests for rotorsim.propulsion — motor thrust, torque, and total wrench."""

import numpy as np
import pytest
from rotorsim.propulsion import motor_thrust, motor_torque, compute_propulsion


# ── motor_thrust ────────────────────────────────────────────────────────────

def test_motor_thrust_zero_rpm_returns_zero():
    assert motor_thrust(0.0, 8.54858e-6) == 0.0


def test_motor_thrust_scales_with_omega_squared():
    kf = 8.5e-6
    T1 = motor_thrust(100.0, kf)
    T2 = motor_thrust(200.0, kf)
    # Doubling omega quadruples thrust
    assert T2 == pytest.approx(4.0 * T1, rel=1e-12)


def test_motor_thrust_linear_in_kf():
    omega = 500.0
    T1 = motor_thrust(omega, 8e-6)
    T2 = motor_thrust(omega, 16e-6)
    assert T2 == pytest.approx(2.0 * T1, rel=1e-12)


def test_motor_thrust_typical_hover_value():
    """A 1.5 kg quad at hover: each motor ~ 0.25 * m * g ≈ 3.68 N."""
    kf = 8.54858e-6
    # 4 motors, total thrust = m*g = 14.71 N, so each ~3.678 N
    T = motor_thrust(655.0, kf)  # ω ≈ 655 rad/s
    assert T == pytest.approx(3.67, rel=0.02)


# ── motor_torque ────────────────────────────────────────────────────────────

def test_motor_torque_zero_rpm_returns_zero():
    assert motor_torque(0.0, 1.6e-7) == 0.0


def test_motor_torque_scales_with_omega_squared():
    km = 1.6e-7
    tau1 = motor_torque(100.0, km)
    tau2 = motor_torque(200.0, km)
    assert tau2 == pytest.approx(4.0 * tau1, rel=1e-12)


def test_motor_torque_linear_in_km():
    omega = 500.0
    tau1 = motor_torque(omega, 1.6e-7)
    tau2 = motor_torque(omega, 3.2e-7)
    assert tau2 == pytest.approx(2.0 * tau1, rel=1e-12)


# ── compute_propulsion ─────────────────────────────────────────────────────

def test_compute_propulsion_hover_symmetry():
    """All four motors at same speed → net torque should be ~0. """
    kf = 8.54858e-6
    km = 1.6e-7
    # Quad X: arm_length=0.255, arm_angle=45° → motor positions
    from rotorsim.core.layout import compute_motor_positions
    positions = compute_motor_positions(0.255, np.deg2rad(45.0), 4)

    omega = 655.0  # rad/s, near hover
    omegas = np.array([omega, omega, omega, omega])
    directions = np.array([1, -1, 1, -1])  # alternating

    thrust, torque = compute_propulsion(omegas, positions, kf, km, directions)

    # Total thrust should be sum of 4 motor thrusts
    expected_per_motor = kf * omega * omega
    expected_total = 4.0 * expected_per_motor
    assert thrust[0] == pytest.approx(0.0, abs=1e-12)  # no lateral thrust
    assert thrust[1] == pytest.approx(0.0, abs=1e-12)
    assert thrust[2] == pytest.approx(expected_total, rel=1e-12)

    # With symmetric geometry and equal omegas, torque should be zero
    # (thrust moments cancel, reaction torques cancel due to alternating directions)
    assert torque[0] == pytest.approx(0.0, abs=1e-10)
    assert torque[1] == pytest.approx(0.0, abs=1e-10)
    assert torque[2] == pytest.approx(0.0, abs=1e-10)


def test_compute_propulsion_roll_moment():
    """Higher thrust on right motors → positive roll torque (about x)."""
    kf = 8.54858e-6
    km = 1.6e-7
    # Quad X: motors at 45°, 135°, 225°, 315°
    # Motors 0 (45°) and 3 (315°) are on the RIGHT side (+x)
    # Motors 1 (135°) and 2 (225°) are on the LEFT side (-x)
    positions = np.array([
        [0.1803, 0.1803, 0.0],   # 45°  — right-front
        [-0.1803, 0.1803, 0.0],  # 135° — left-front
        [-0.1803, -0.1803, 0.0], # 225° — left-rear
        [0.1803, -0.1803, 0.0],  # 315° — right-rear
    ])
    directions = np.array([1, -1, 1, -1])

    omega_base = 500.0
    omegas = np.array([omega_base + 100, omega_base, omega_base, omega_base + 100])

    thrust, torque = compute_propulsion(omegas, positions, kf, km, directions)

    # Right motors (0,3) produce more thrust → positive roll torque about x
    # (thrust on right side creates moment that rolls left side up, i.e., +τ_x)
    assert torque[0] > 0.0


def test_compute_propulsion_pitch_moment():
    """More thrust on front (+x) motors → negative pitch torque (nose down)."""
    kf = 1e-5
    km = 1e-7
    # Simple geometry: front motor at (+L, 0), rear at (-L, 0)
    L = 0.3
    positions = np.array([
        [L, 0.0, 0.0],    # front
        [-L, 0.0, 0.0],   # rear
        [0.0, L, 0.0],    # right
        [0.0, -L, 0.0],   # left
    ])
    directions = np.array([1, -1, 1, -1])

    omega_base = 400.0
    # Front motor spins faster
    omegas = np.array([omega_base + 100, omega_base, omega_base, omega_base])

    thrust, torque = compute_propulsion(omegas, positions, kf, km, directions)

    # Front motor at (+L, 0, 0): r × F = (0, -L*T_front, 0) = nose-down pitch
    assert torque[1] < 0.0  # -τ_y → nose down


def test_compute_propulsion_yaw_torque():
    """Net reaction torque from spin directions."""
    kf = 8.54858e-6
    km = 1.6e-7
    positions = np.array([
        [0.18, 0.18, 0.0], [-0.18, 0.18, 0.0],
        [-0.18, -0.18, 0.0], [0.18, -0.18, 0.0],
    ])
    omega = 400.0
    omegas = np.array([omega + 50, omega, omega + 50, omega])
    directions = np.array([1, -1, 1, -1])

    thrust, torque = compute_propulsion(omegas, positions, kf, km, directions)

    # CCW motors (0,2) spin faster → net reaction torque in -z (more CCW → CW reaction)
    # direction +1 → reaction torque = -km*ω² in z
    # ω₀ > ω₁, ω₂ > ω₃ → net -z torque (negative yaw)
    assert torque[2] < 0.0


def test_compute_propulsion_single_motor():
    """Single motor at origin: thrust along +z, torque from reaction only."""
    kf = 1e-6
    km = 1e-7
    positions = np.array([[0.0, 0.0, 0.0]])  # at CoM
    omegas = np.array([300.0])
    directions = np.array([1])  # CCW

    thrust, torque = compute_propulsion(omegas, positions, kf, km, directions)

    assert thrust[0] == 0.0
    assert thrust[1] == 0.0
    assert thrust[2] == pytest.approx(kf * 300.0 * 300.0)

    # Reaction torque on body from CCW motor: -z
    assert torque[0] == 0.0
    assert torque[1] == 0.0
    assert torque[2] == pytest.approx(-km * 300.0 * 300.0)


def test_compute_propulsion_raises_on_mismatched_arrays():
    positions = np.array([[0.18, 0.18, 0.0], [-0.18, 0.18, 0.0], [-0.18, -0.18, 0.0], [0.18, -0.18, 0.0]])

    with pytest.raises(ValueError):
        compute_propulsion(
            np.array([100.0, 200.0]),  # 2 omegas
            positions,                  # 4 positions
            1e-6, 1e-7,
            np.array([1, -1, 1, -1])    # 4 directions
        )
