"""Tests for rotorsim.core.simulator — 6DOF rigid-body simulation loop."""

import numpy as np
import pytest
from rotorsim.io.config import RotorConfig, InertiaConfig
from rotorsim.core.state import SimState
from rotorsim.core.simulator import Simulator


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def quad_config():
    """Standard quad X configuration."""
    return RotorConfig(
        mass=1.5,
        inertia=InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06),
        arm_length=0.255,
        arm_angle=np.deg2rad(45.0),
        motor_count=4,
        kf=8.54858e-6,
        km=1.6e-7,
        motor_tau=0.02,
        g=9.80665,
        method="rk4",
        dt=0.001,
        cd=0.0,  # no drag by default — tests set cd explicitly when needed
    )


@pytest.fixture
def sim(quad_config):
    """Fresh simulator with defaults."""
    return Simulator(quad_config)


# ── Constructor ──────────────────────────────────────────────────────────────

def test_simulator_creation(sim):
    assert sim.dt == 0.001
    assert sim.mass == 1.5
    assert sim.motor_count == 4
    assert isinstance(sim.state, SimState)


def test_simulator_default_state_is_origin(sim):
    state = sim.state
    assert np.allclose(state.pos, [0, 0, 0])
    assert np.allclose(state.vel, [0, 0, 0])
    assert np.allclose(state.quat, [1, 0, 0, 0])
    assert np.allclose(state.omega, [0, 0, 0])


def test_simulator_custom_initial_state(quad_config, sim):
    custom = SimState(
        pos=np.array([10.0, 20.0, -50.0]),
        vel=np.array([1.0, 0.0, 0.0]),
    )
    sim2 = Simulator(quad_config, initial_state=custom)
    assert np.allclose(sim2.state.pos, [10, 20, -50])
    assert np.allclose(sim2.state.vel, [1, 0, 0])


# ── Hover ────────────────────────────────────────────────────────────────────

def test_hover_maintains_altitude(sim):
    """Perfect hover thrust = weight → no vertical acceleration."""
    # Compute hover omega: 4 * kf * ω² = m * g  →  ω = sqrt(m*g / (4*kf))
    hover_omega = np.sqrt(sim.mass * 9.80665 / (4 * 8.54858e-6))
    omegas = np.full(4, hover_omega)
    directions = np.array([1, -1, 1, -1])

    z0 = sim.state.z

    for _ in range(100):
        sim.step(omegas, directions)

    # After 100 steps (0.1s), altitude should be nearly unchanged
    assert sim.state.z == pytest.approx(z0, abs=1e-6)
    # Velocity should remain near zero
    assert sim.state.vz == pytest.approx(0.0, abs=1e-6)
    # Attitude should remain level
    assert sim.state.quat[0] == pytest.approx(1.0, abs=1e-6)


def test_hover_zero_angular_velocity(sim):
    """At hover with symmetric thrust, angular velocity stays zero."""
    hover_omega = np.sqrt(sim.mass * 9.80665 / (4 * 8.54858e-6))
    omegas = np.full(4, hover_omega)
    directions = np.array([1, -1, 1, -1])

    for _ in range(100):
        sim.step(omegas, directions)

    assert sim.state.p == pytest.approx(0.0, abs=1e-8)
    assert sim.state.q_rate == pytest.approx(0.0, abs=1e-8)
    assert sim.state.r == pytest.approx(0.0, abs=1e-8)


# ── Free-fall ────────────────────────────────────────────────────────────────

def test_freefall_acceleration(sim):
    """With zero thrust, quad falls at g."""
    omegas = np.zeros(4)
    directions = np.array([1, -1, 1, -1])

    z0 = sim.state.z

    for _ in range(500):  # 0.5s
        sim.step(omegas, directions)

    # After t=0.5s, vz ≈ -g*t = -4.903 (z is up positive, so falling = negative vz)
    expected_vz = -9.80665 * 0.5
    assert sim.state.vz == pytest.approx(expected_vz, rel=1e-5)

    # z(t) = z0 - 0.5 * g * t²  →  Δz ≈ -1.226 m
    dz = sim.state.z - z0
    assert dz == pytest.approx(-0.5 * 9.80665 * 0.5**2, rel=1e-4)


def test_freefall_no_horizontal_drift(sim):
    """Free-fall with no initial velocity should not drift horizontally."""
    omegas = np.zeros(4)
    directions = np.array([1, -1, 1, -1])

    for _ in range(100):
        sim.step(omegas, directions)

    assert sim.state.x == pytest.approx(0.0, abs=1e-12)
    assert sim.state.y == pytest.approx(0.0, abs=1e-12)


# ── Rotation ─────────────────────────────────────────────────────────────────

def test_yaw_torque_creates_angular_velocity(sim):
    """Net yaw torque → nonzero r (yaw rate)."""
    omega_base = 500.0
    # CCW motors (0,2) faster than CW (1,3) → net yaw torque
    omegas = np.array([omega_base + 50, omega_base, omega_base + 50, omega_base])
    directions = np.array([1, -1, 1, -1])

    for _ in range(50):
        sim.step(omegas, directions)

    # Should have accumulated yaw rate
    assert abs(sim.state.r) > 1e-6


def test_roll_torque_creates_angular_velocity(sim):
    """Asymmetric thrust → roll rate."""
    omega_base = 500.0
    # Front motors (0, 1) faster → positive roll (right side up).
    # Quad X at 45°: motors 0 (45°) and 1 (135°) both have y>0 → +τ_x from r×F.
    # Motors 2,3 (y<0) are baseline → net +τ_x = pure roll.
    omegas = np.array([omega_base + 80, omega_base + 80, omega_base, omega_base])
    directions = np.array([1, -1, 1, -1])

    for _ in range(50):
        sim.step(omegas, directions)

    assert sim.state.p > 1e-6  # positive roll rate


# ── Integration methods ─────────────────────────────────────────────────────

def test_euler_vs_rk4_divergence(quad_config):
    """RK4 should be more accurate than Euler for orbital-like dynamics."""
    quad_config.dt = 0.01
    quad_config.method = "euler"
    sim_euler = Simulator(quad_config)

    quad_config.method = "rk4"
    sim_rk4 = Simulator(quad_config)

    # Tilt 30° about y-axis: q = [cos(θ/2), 0, sin(θ/2), 0]
    theta = np.deg2rad(30)
    q_tilt = np.array([np.cos(theta / 2), 0.0, np.sin(theta / 2), 0.0])
    init_state = SimState(quat=q_tilt)
    sim_euler.state = init_state.copy()
    sim_rk4.state = init_state.copy()

    omegas = np.zeros(4)
    directions = np.array([1, -1, 1, -1])

    for _ in range(200):  # 2 seconds
        sim_euler.step(omegas, directions)
        sim_rk4.step(omegas, directions)

    # RK4 should conserve energy better → less position drift divergence
    # (this is a qualitative test — both should be in the ballpark)
    diff = np.linalg.norm(sim_euler.state.pos - sim_rk4.state.pos)
    # After 2s, the difference should be measurable but not huge
    assert 1e-4 < diff < 1.0


# ── Edge Cases ───────────────────────────────────────────────────────────────

def test_step_raises_on_wrong_omega_count(sim):
    with pytest.raises(ValueError):
        sim.step(np.array([100.0, 200.0, 300.0]), np.array([1, -1, 1, -1]))


def test_step_raises_on_wrong_directions_count(sim):
    with pytest.raises(ValueError):
        sim.step(np.full(4, 500.0), np.array([1, -1]))


def test_simulator_keeps_time(sim):
    """Simulator should track elapsed time."""
    assert sim.t == 0.0
    omegas = np.full(4, 500.0)
    directions = np.array([1, -1, 1, -1])

    sim.step(omegas, directions)
    assert sim.t == pytest.approx(0.001)
    sim.step(omegas, directions)
    assert sim.t == pytest.approx(0.002)
