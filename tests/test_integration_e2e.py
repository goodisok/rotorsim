"""End-to-end integration tests for rotorsim — long simulations and physical realism.

These tests run longer simulations to catch energy drift, quaternion
normalization issues, and integration errors that unit tests may miss.
"""

import numpy as np
import pytest
from rotorsim.io.config import RotorConfig, InertiaConfig
from rotorsim.core.state import SimState
from rotorsim.core.simulator import Simulator


@pytest.fixture
def quad_config():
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
    )


# ── Energy conservation ──────────────────────────────────────────────────────

def test_energy_conservation_freefall():
    """Total mechanical energy close to constant during free fall (no drag)."""
    cfg = RotorConfig(
        mass=1.5,
        inertia=InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06),
        arm_length=0.255,
        arm_angle=np.deg2rad(45.0),
        motor_count=4,
        kf=0.0,  # no thrust — purely conservative
        km=0.0,
        motor_tau=0.02,
        g=9.80665,
        method="rk4",
        dt=0.001,
        cd=0.0,   # no drag — energy conservation test
    )

    # Start at altitude with some initial velocity
    init = SimState(pos=np.array([0, 0, 100.0]), vel=np.array([5.0, 0, 0]))
    sim = Simulator(cfg, initial_state=init)

    # Compute initial mechanical energy: E = mgh + 0.5*m*v² + 0.5*I_ω²
    # (origin at z=0, no rotation)
    E0 = cfg.mass * cfg.g * 100.0 + 0.5 * cfg.mass * 25.0
    energies = [E0]

    zero_omega = np.zeros(4)
    directions = np.array([1, -1, 1, -1])

    for _ in range(2000):  # 2 seconds
        sim.step(zero_omega, directions)
        s = sim.state
        E = s.z * cfg.mass * cfg.g  # potential
        E += 0.5 * cfg.mass * np.dot(s.vel, s.vel)  # translational KE
        E += 0.5 * np.dot(s.omega, cfg.inertia.as_diagonal() @ s.omega)  # rotational KE
        energies.append(E)

    # RK4 should keep energy drift under 0.1% of initial energy over 2s
    max_drift = max(abs(e - E0) for e in energies) / E0
    assert max_drift < 0.001, f"Energy drift {max_drift:.6f} exceeds 0.1%"


def test_quaternion_stays_normalized():
    """Quaternion norm should stay close to 1.0 over long simulation."""
    cfg = RotorConfig(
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
    )
    sim = Simulator(cfg)
    hover_omega = np.sqrt(sim.mass * 9.80665 / (4 * 8.54858e-6))
    omegas = np.full(4, hover_omega)
    directions = np.array([1, -1, 1, -1])

    for step in range(5000):  # 5 seconds
        sim.step(omegas, directions)
        norm = np.linalg.norm(sim.state.quat)
        assert abs(norm - 1.0) < 1e-10, f"Quat norm drifted at step {step}: {norm}"


# ── Long-duration hover stability ────────────────────────────────────────────

def test_long_hover_stability():
    """Hover for 1000 steps — position and attitude stay bounded."""
    cfg = RotorConfig(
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
    )
    sim = Simulator(cfg)

    hover_omega = np.sqrt(sim.mass * 9.80665 / (4 * 8.54858e-6))
    omegas = np.full(4, hover_omega)
    directions = np.array([1, -1, 1, -1])

    z0 = sim.state.z

    for _ in range(1000):  # 1 second
        sim.step(omegas, directions)

    # Altitude within 1µm of start
    assert abs(sim.state.z - z0) < 1e-6
    # Velocity components near zero
    assert abs(sim.state.vz) < 1e-8
    # Attitude near identity
    assert sim.state.quat[0] == pytest.approx(1.0, abs=1e-10)


# ── Simple ascent maneuver ────────────────────────────────────────────────────

def test_climb_and_level():
    """Higher than hover thrust → climb. Then reduce to hover → level off."""
    cfg = RotorConfig(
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
    )
    sim = Simulator(cfg)
    hover_omega = np.sqrt(sim.mass * 9.80665 / (4 * 8.54858e-6))
    directions = np.array([1, -1, 1, -1])

    z0 = sim.state.z

    # Phase 1: Climb for 0.5s with 20% extra thrust
    climb_omega = hover_omega * np.sqrt(1.2)
    for _ in range(500):
        sim.step(np.full(4, climb_omega), directions)

    # Should have climbed
    assert sim.state.z > z0 + 0.01  # at least 1cm
    assert sim.state.vz > 0.0  # positive climb rate

    # Phase 2: Reduce to 90% hover thrust — velocity should decrease
    # (net force = 0.9*weight - weight = -0.1*weight, downward)
    reduced_omega = hover_omega * np.sqrt(0.9)
    vz_before = sim.state.vz
    for _ in range(500):
        sim.step(np.full(4, reduced_omega), directions)

    # Climb rate should have decreased (gravity decelerates)
    assert sim.state.vz < vz_before


# ── Multiple instances ────────────────────────────────────────────────────────

def test_independent_simulators():
    """Two simulators with same config should produce identical results,
    and modifications to one should not affect the other."""
    cfg = RotorConfig(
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
    )
    hover_omega = np.sqrt(1.5 * 9.80665 / (4 * 8.54858e-6))
    directions = np.array([1, -1, 1, -1])

    sim1 = Simulator(cfg)
    sim2 = Simulator(cfg)

    for _ in range(100):
        sim1.step(np.full(4, hover_omega), directions)
        sim2.step(np.full(4, hover_omega), directions)

    assert np.allclose(sim1.state.pos, sim2.state.pos)

    # Modify sim1 only
    sim1.step(np.full(4, hover_omega * 1.5), directions)
    sim2.step(np.full(4, hover_omega), directions)

    # They should now diverge
    assert not np.allclose(sim1.state.pos, sim2.state.pos)
