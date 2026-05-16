"""Tests for first-order motor dynamics model."""

import numpy as np
import pytest
from rotorsim.core.motor_dynamics import MotorDynamics


class TestMotorDynamicsSteadyState:
    """When omega == omega_cmd, nothing should change."""

    def test_steady_state_no_change(self):
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        omega = 500.0
        omega_cmd = 500.0
        new_omega = dyn.update(omega, omega_cmd)
        assert new_omega == pytest.approx(500.0)

    def test_zero_speed_no_change(self):
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        new_omega = dyn.update(0.0, 0.0)
        assert new_omega == pytest.approx(0.0)


class TestMotorDynamicsApproach:
    """Omega approaches omega_cmd asymptotically."""

    def test_spool_up_from_zero(self):
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        omega = 0.0
        omega_cmd = 1000.0
        for _ in range(200):  # 10*tau
            omega = dyn.update(omega, omega_cmd)
        # After 10*tau (e^(-10) ≈ 4.5e-5), should be very close
        assert omega == pytest.approx(1000.0, rel=1e-4)

    def test_spool_down_to_zero(self):
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        omega = 1000.0
        omega_cmd = 0.0
        for _ in range(200):
            omega = dyn.update(omega, omega_cmd)
        assert omega == pytest.approx(0.0, abs=1.0)

    def test_approaches_from_below(self):
        """omega starts below omega_cmd — should increase."""
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        omega = 100.0
        omega_cmd = 500.0
        omega_new = dyn.update(omega, omega_cmd)
        assert omega_new > omega
        assert omega_new < omega_cmd

    def test_approaches_from_above(self):
        """omega starts above omega_cmd — should decrease."""
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        omega = 900.0
        omega_cmd = 500.0
        omega_new = dyn.update(omega, omega_cmd)
        assert omega_new < omega
        assert omega_new > omega_cmd


class TestMotorDynamicsTauEffect:
    """Larger tau → slower response."""

    def test_larger_tau_slower_response(self):
        tau_small = 0.005
        tau_large = 0.05

        dyn_small = MotorDynamics(tau=tau_small, dt=0.001)
        dyn_large = MotorDynamics(tau=tau_large, dt=0.001)

        # After one step from 0 → 1000
        omega_small = dyn_small.update(0.0, 1000.0)
        omega_large = dyn_large.update(0.0, 1000.0)

        # Smaller tau = faster approach = larger step
        assert omega_small > omega_large


class TestMotorDynamicsValidation:
    """Input validation."""

    def test_negative_omega_clamped(self):
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        omega = 0.0
        omega_cmd = -500.0
        new = dyn.update(omega, omega_cmd)
        assert new >= 0.0

    def test_negative_tau_raises(self):
        with pytest.raises(ValueError):
            MotorDynamics(tau=-0.02, dt=0.001)

    def test_zero_tau_raises(self):
        with pytest.raises(ValueError):
            MotorDynamics(tau=0.0, dt=0.001)

    def test_negative_dt_raises(self):
        with pytest.raises(ValueError):
            MotorDynamics(tau=0.02, dt=-0.001)


class TestMotorDynamicsReset:
    """Reset state."""

    def test_reset_sets_omega_to_zero(self):
        dyn = MotorDynamics(tau=0.02, dt=0.001)
        dyn.update(0.0, 1000.0)
        dyn.reset()
        assert dyn.omega == 0.0
