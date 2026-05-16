"""Tests for air drag force model."""

import numpy as np
from rotorsim.forces.drag import drag_force_world


class TestDragBasic:
    """Basic drag force properties."""

    CD = 0.5
    AREA = 0.1

    def test_zero_velocity(self):
        """Drag force is zero for zero velocity."""
        f = drag_force_world(np.zeros(3))
        assert np.all(f == 0.0)

    def test_drag_opposes_velocity(self):
        """Drag force points opposite to velocity direction."""
        v = np.array([10.0, 0.0, 0.0])
        f = drag_force_world(v, cd=self.CD, area=self.AREA)
        # Drag should be negative along x (opposite to velocity)
        assert f[0] < 0
        assert f[1] == 0
        assert f[2] == 0

    def test_drag_opposes_arbitrary_direction(self):
        """Drag opposes velocity for any direction."""
        v = np.array([3.0, -4.0, 5.0])
        f = drag_force_world(v, cd=self.CD, area=self.AREA)
        # Dot product with velocity should be negative
        assert np.dot(f, v) < 0
        # Direction should be exactly opposite: f × v = 0
        cross = np.cross(f, v)
        assert np.allclose(cross, 0.0)

    def test_drag_scales_with_v_squared(self):
        """Drag magnitude scales with v² (quadratic drag)."""
        v1 = np.array([5.0, 0.0, 0.0])
        v2 = np.array([10.0, 0.0, 0.0])  # double speed

        f1 = drag_force_world(v1, cd=self.CD, area=self.AREA)
        f2 = drag_force_world(v2, cd=self.CD, area=self.AREA)

        # Double speed → 4× drag magnitude
        ratio = np.linalg.norm(f2) / np.linalg.norm(f1)
        assert np.allclose(ratio, 4.0)

    def test_zero_drag_coefficient(self):
        """Zero C_d gives zero drag even with velocity."""
        v = np.array([10.0, 0.0, 0.0])
        f = drag_force_world(v, cd=0.0, area=self.AREA)
        assert np.all(f == 0.0)

    def test_area_proportionality(self):
        """Double area → double drag."""
        v = np.array([5.0, 0.0, 0.0])
        f1 = drag_force_world(v, cd=self.CD, area=0.05)
        f2 = drag_force_world(v, cd=self.CD, area=0.10)  # double area

        ratio = np.linalg.norm(f2) / np.linalg.norm(f1)
        assert np.allclose(ratio, 2.0)

    def test_density_proportionality(self):
        """Drag scales linearly with air density ρ."""
        v = np.array([5.0, 0.0, 0.0])
        f_sea = drag_force_world(v, cd=self.CD, area=self.AREA, rho=1.225)
        f_high = drag_force_world(v, cd=self.CD, area=self.AREA, rho=0.5)

        ratio = np.linalg.norm(f_sea) / np.linalg.norm(f_high)
        # 1.225 / 0.5 = 2.45
        assert np.allclose(ratio, 1.225 / 0.5)

    def test_slow_velocity_small_drag(self):
        """Very slow velocity produces negligible drag (no division by zero)."""
        v = np.array([1e-6, 0.0, 0.0])
        f = drag_force_world(v, cd=self.CD, area=self.AREA)
        # Force should be finite and small
        assert np.all(np.isfinite(f))
        assert np.linalg.norm(f) < 1e-10


class TestDragIntegration:
    """Integration: terminal velocity from freefall with drag."""

    def test_freefall_approaches_terminal_velocity(self):
        """Quad in freefall with drag approaches terminal velocity."""
        from rotorsim.core.simulator import Simulator
        from rotorsim.io.config import RotorConfig, InertiaConfig

        mass = 1.5
        g = 9.80665
        cd = 0.5
        area = 0.1
        rho = 1.225  # sea level

        # Terminal velocity: mg = 0.5·ρ·Cd·A·vt²
        vt_sq = 2 * mass * g / (rho * cd * area)
        vt = np.sqrt(vt_sq)  # ~22 m/s

        cfg = RotorConfig(
            mass=mass, arm_length=0.255, arm_angle=0.7854,
            motor_count=4, kf=8.54858e-6, km=1.6e-7,
            g=g, dt=0.001, method='rk4',
            cd=cd, body_area=area,
        )
        sim = Simulator(cfg)

        # Freefall: zero thrust, no motor torques
        omegas = np.zeros(4)
        dirs = np.array([1, -1, 1, -1])

        for _ in range(10000):  # 10 seconds
            sim.step(omegas, dirs)

        # Velocity should be negative z (falling down, z-up positive)
        # and magnitude should be approaching terminal
        vz = sim.state.vel[2]
        assert vz < 0  # falling
        abs_vz = abs(vz)

        # Should be near terminal velocity after 10s
        # not exact (exponential approach), but within ~30%
        # More precisely: v(t) = vt * tanh(gt/vt)
        # After 10s: tanh(9.81*10/22) = tanh(4.46) ≈ 0.9997 → basically vt
        assert abs_vz > 0.95 * vt, f"vz={abs_vz}, vt={vt}"
        assert abs_vz < 1.05 * vt, f"vz={abs_vz}, vt={vt}"
