"""
test_gravity.py — Unit tests for rotorsim.forces.gravity.

Tests world-frame and body-frame gravity force computation.
"""

import numpy as np
import pytest
from rotorsim.forces.gravity import gravity_force_world, gravity_force_body
from rotorsim.math.rotation import euler_to_quat


class TestGravityForceWorld:
    """Gravity in world frame is always [0, 0, -m*g]."""

    def test_stationary_quad(self):
        """Gravity points downward with magnitude m*g."""
        mass, g = 1.5, 9.81
        F = gravity_force_world(mass, g)
        np.testing.assert_allclose(F, [0.0, 0.0, -mass * g])
        assert F.shape == (3,)

    def test_different_mass(self):
        """Heavier vehicle = proportionally larger force."""
        F1 = gravity_force_world(1.0, 9.81)
        F2 = gravity_force_world(2.0, 9.81)
        assert F2[2] == 2.0 * F1[2]


class TestGravityForceBody:
    """Body-frame gravity depends on attitude."""

    def test_level_flight(self):
        """When level (identity quat), body = world gravity."""
        q = np.array([1.0, 0.0, 0.0, 0.0])
        F = gravity_force_body(q, 1.0, 9.81)
        np.testing.assert_allclose(F, [0.0, 0.0, -9.81])

    def test_90_deg_pitch_up(self):
        """Pitch up 90°: gravity forward in body frame."""
        q = euler_to_quat(0.0, np.pi / 2, 0.0)  # yaw=0, pitch=90°, roll=0
        F = gravity_force_body(q, 1.0, 9.81)
        # Gravity points down in world → forward (+x) in body
        assert F[0] < -9.7  # approximately -9.81
        assert abs(F[2]) < 0.1  # near-zero vertical

    def test_45_deg_roll_right(self):
        """Roll right 45°: gravity has +y component in body."""
        q = euler_to_quat(0.0, 0.0, np.pi / 4)
        F = gravity_force_body(q, 1.0, 9.81)
        # z component = 9.81 * cos(45°) ≈ 6.94
        assert abs(F[2] + 9.81 * np.cos(np.pi / 4)) < 0.01
        # y component = 9.81 * sin(45°) ≈ 6.94 (positive because roll right)
        assert F[1] > 6.8

    def test_magnitude_preserved(self):
        """|F_body| = |F_world| = m*g regardless of attitude."""
        q = euler_to_quat(np.deg2rad(30), np.deg2rad(20), np.deg2rad(10))
        F_body = gravity_force_body(q, 2.0, 9.81)
        np.testing.assert_allclose(np.linalg.norm(F_body), 2.0 * 9.81, rtol=1e-12)
