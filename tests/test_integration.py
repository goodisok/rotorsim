"""
test_integration.py — Unit tests for rotorsim.core.integration.

Tests Euler, Midpoint, and RK4 integrators with simple ODEs
where exact solutions are known.
"""

import numpy as np
import pytest
from rotorsim.core.integration import rk4_step, euler_step, midpoint_step


# ── Simple test ODEs with known solutions ────────────────────────────────────

def exponential_ode(t, y):
    """dy/dt = -y  →  y(t) = y0 * exp(-t)."""
    return -y


def harmonic_ode(t, y):
    """dy/dt = [y[1], -y[0]]  →  y = [cos t, -sin t] for y0=[1,0]."""
    return np.array([y[1], -y[0]])


def constant_ode(t, y):
    """dy/dt = 1 → y = y0 + t."""
    return 1.0


# ── Tests ───────────────────────────────────────────────────────────────────

class TestEulerStep:
    """Forward Euler: y_{n+1} = y_n + h * f(t_n, y_n)."""

    def test_exponential_decay(self):
        """Euler on dy/dt = -y with small h stays close to exp(-t)."""
        y = 1.0
        t, h = 0.0, 0.01
        for _ in range(100):
            y = euler_step(exponential_ode, t, y, h)
            t += h
        expected = np.exp(-1.0)
        # Euler has O(h) error, so tolerance is generous
        assert abs(y - expected) < 0.02

    def test_constant_ode(self):
        """Euler on dy/dt = 1: after 10 steps, y = y0 + 10*h."""
        y = 0.0
        h = 0.1
        for i in range(10):
            y = euler_step(constant_ode, i * h, y, h)
        assert y == pytest.approx(1.0)


class TestMidpointStep:
    """Midpoint: y_{n+1} = y_n + h * f(t_n + h/2, y_n + h/2 * k1)."""

    def test_exponential_decay(self):
        """Midpoint should be more accurate than Euler."""
        y = 1.0
        t, h = 0.0, 0.01
        for _ in range(100):
            y = midpoint_step(exponential_ode, t, y, h)
            t += h
        expected = np.exp(-1.0)
        assert abs(y - expected) < 0.001

    def test_harmonic_oscillator(self):
        """Midpoint should preserve amplitude for harmonic oscillator."""
        y = np.array([1.0, 0.0])
        t, h = 0.0, 0.001
        for _ in range(2000):  # 2 seconds
            y = midpoint_step(harmonic_ode, t, y, h)
            t += h
        # Amplitude should remain near 1
        r = np.sqrt(y[0] ** 2 + y[1] ** 2)
        assert abs(r - 1.0) < 1e-3


class TestRK4Step:
    """Classical RK4: O(h⁴) accuracy."""

    def test_exponential_decay(self):
        """RK4 on dy/dt = -y matches exp(-t) within 1e-9 with h=0.01."""
        y = 1.0
        t, h = 0.0, 0.01
        for _ in range(100):
            y = rk4_step(exponential_ode, t, y, h)
            t += h
        expected = np.exp(-1.0)
        assert abs(y - expected) < 1e-9

    def test_harmonic_oscillator(self):
        """RK4 preserves harmonic oscillator amplitude."""
        y = np.array([1.0, 0.0])
        t, h = 0.0, 0.001
        for _ in range(1000):  # 1 second
            y = rk4_step(harmonic_ode, t, y, h)
            t += h
        r = np.sqrt(y[0] ** 2 + y[1] ** 2)
        assert abs(r - 1.0) < 1e-10

    def test_constant_ode_exact(self):
        """RK4 on dy/dt = 1 is exact (no truncation error)."""
        y = 0.0
        for i in range(10):
            y = rk4_step(constant_ode, i * 0.1, y, 0.1)
        assert y == pytest.approx(1.0)

    def test_perfect_quadratic(self):
        """RK4 is exact for polynomials up to degree 4, not just linear."""

        def quadratic_ode(t, y):
            return 2 * t  # dy/dt = 2t, exact: y = t²

        y = 0.0
        for i in range(10):
            y = rk4_step(quadratic_ode, i * 0.1, y, 0.1)
        assert y == pytest.approx(1.0 ** 2)  # = 1.0
