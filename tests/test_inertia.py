"""Tests for inertia tensor — full symmetric 3×3 support and physical behavior."""

import numpy as np
import pytest
from rotorsim.io.config import InertiaConfig


class TestInertiaConfig:
    """InertiaConfig construction and properties."""

    def test_default_is_diagonal(self):
        """Default InertiaConfig has diagonal tensor."""
        I = InertiaConfig()
        mat = I.as_matrix()
        # Off-diagonals should be zero
        assert mat[0, 1] == 0.0
        assert mat[0, 2] == 0.0
        assert mat[1, 0] == 0.0
        assert mat[1, 2] == 0.0
        assert mat[2, 0] == 0.0
        assert mat[2, 1] == 0.0

    def test_custom_diagonal(self):
        """Custom diagonal values preserved."""
        I = InertiaConfig(Ixx=0.05, Iyy=0.04, Izz=0.10)
        mat = I.as_matrix()
        assert mat[0, 0] == 0.05
        assert mat[1, 1] == 0.04
        assert mat[2, 2] == 0.10

    def test_matrix_is_symmetric(self):
        """Inertia matrix is always symmetric."""
        I = InertiaConfig(Ixx=0.05, Iyy=0.04, Izz=0.10,
                          Ixy=0.001, Ixz=0.002, Iyz=0.003)
        mat = I.as_matrix()
        assert np.allclose(mat, mat.T)

    def test_off_diagonal_terms(self):
        """Products of inertia set correctly."""
        I = InertiaConfig(Ixx=0.05, Iyy=0.04, Izz=0.10,
                          Ixy=0.001, Ixz=-0.002, Iyz=0.003)
        mat = I.as_matrix()
        assert mat[0, 1] == 0.001
        assert mat[1, 0] == 0.001
        assert mat[0, 2] == -0.002
        assert mat[2, 0] == -0.002
        assert mat[1, 2] == 0.003
        assert mat[2, 1] == 0.003

    def test_positive_definite_diagonal(self):
        """Diagonal inertia with positive Ixx, Iyy, Izz is positive definite."""
        I = InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06)
        mat = I.as_matrix()
        evals = np.linalg.eigvalsh(mat)
        assert np.all(evals > 0)

    def test_as_diagonal_backward_compatible(self):
        """as_diagonal() returns 3×3 diagonal for backward compat."""
        I = InertiaConfig(Ixx=0.05, Iyy=0.04, Izz=0.10)
        diag = I.as_diagonal()
        assert diag.shape == (3, 3)
        assert diag[0, 0] == 0.05
        assert diag[1, 1] == 0.04
        assert diag[2, 2] == 0.10
        # Off-diagonals zero (as_diagonal ignores off-diag terms)
        assert diag[0, 1] == 0.0


class TestInertiaInv:
    """Inertia inverse physical behaviors."""

    def test_inv_times_I_is_identity(self):
        """I_inv @ I = identity."""
        I = InertiaConfig(Ixx=0.05, Iyy=0.04, Izz=0.10,
                          Ixy=0.001, Ixz=0.002, Iyz=0.003)
        mat = I.as_matrix()
        I_inv = I.inv()
        product = I_inv @ mat
        assert np.allclose(product, np.eye(3), atol=1e-15)

    def test_small_off_diagonal_near_diagonal_inv(self):
        """With very small off-diagonal terms, I_inv ≈ diagonal(1/Ixx, 1/Iyy, 1/Izz)."""
        I = InertiaConfig(Ixx=0.05, Iyy=0.04, Izz=0.10,
                          Ixy=1e-8, Ixz=1e-8, Iyz=1e-8)
        I_inv = I.inv()
        assert np.allclose(I_inv[0, 0], 1.0 / 0.05, rtol=1e-6)
        assert np.allclose(I_inv[1, 1], 1.0 / 0.04, rtol=1e-6)
        assert np.allclose(I_inv[2, 2], 1.0 / 0.10, rtol=1e-6)

    def test_IxIy_equal_z_torque_couples(self):
        """With Ixx=Iyy, yaw torque produces no roll/pitch coupling."""
        I = InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06,
                          Ixy=0.0, Ixz=0.0, Iyz=0.0)
        I_inv = I.inv()
        tau = np.array([0.0, 0.0, 1.0])  # pure yaw torque
        alpha = I_inv @ tau
        # Only α_z should be nonzero
        assert abs(alpha[0]) < 1e-15
        assert abs(alpha[1]) < 1e-15
        assert alpha[2] > 0


class TestInertiaInSimulator:
    """Inertia tensor integration with simulator angular dynamics."""

    def test_diagonal_inertia_yaw_only(self):
        """Axisymmetric quad: yaw torque → only ω_z changes."""
        from rotorsim.core.simulator import Simulator
        from rotorsim.io.config import RotorConfig
        from rotorsim.core.state import SimState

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
            dt=0.001,
            method='rk4',
            cd=0.0,
        )
        sim = Simulator(cfg)

        # Create pure yaw torque: CW motors (1,3) stronger → CCW yaw
        # Directions: 0=CCW(+1), 1=CW(-1), 2=CCW(+1), 3=CW(-1)
        omega_base = 500.0
        # Boost CW motors (increase their torque)
        omegas = np.array([omega_base, omega_base + 100,
                           omega_base, omega_base + 100])
        directions = np.array([1, -1, 1, -1])

        for _ in range(100):  # 0.1s
            sim.step(omegas, directions)

        omega = sim.state.omega
        # roll and pitch rates should be much smaller than yaw rate
        assert abs(omega[0]) < 1e-6  # p ≈ 0
        assert abs(omega[1]) < 1e-6  # q ≈ 0
        assert omega[2] > 1e-3  # r > 0 (nonzero yaw)

    def test_Izz_larger_slower_yaw(self):
        """Larger Izz → proportionally smaller yaw acceleration."""
        from rotorsim.core.simulator import Simulator
        from rotorsim.io.config import RotorConfig

        # Same torque, different Izz
        def run_yaw_test(izz):
            cfg = RotorConfig(
                mass=1.5,
                inertia=InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=izz),
                arm_length=0.255, arm_angle=np.deg2rad(45.0),
                motor_count=4, kf=8.54858e-6, km=1.6e-7,
                motor_tau=0.02, g=9.80665, dt=0.001, method='rk4',
                cd=0.0,
            )
            sim = Simulator(cfg)
            omega_base = 500.0
            omegas = np.array([omega_base, omega_base + 100,
                               omega_base, omega_base + 100])
            directions = np.array([1, -1, 1, -1])
            for _ in range(100):
                sim.step(omegas, directions)
            return abs(sim.state.r)

        r_small = run_yaw_test(0.06)
        r_large = run_yaw_test(0.12)  # double Izz

        # Double Izz → roughly half the yaw rate
        ratio = r_small / r_large
        # Not exactly 2× because gyroscopic coupling, but close
        assert 1.5 < ratio < 3.0, f"Expected ratio ~2, got {ratio}"
