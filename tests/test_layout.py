"""
test_layout.py — Unit tests for rotorsim.core.layout.

Tests motor position computation from arm_length and arm_angle.
"""

import numpy as np
import pytest
from rotorsim.core.layout import compute_motor_positions


class TestComputeMotorPositions:
    """Motor position layout computation."""

    def test_quad_x_positions(self):
        """Quad X: arm_angle=45°, 4 motors at 45°, 135°, 225°, 315°."""
        L = 0.255
        angle = np.deg2rad(45.0)
        positions = compute_motor_positions(arm_length=L, arm_angle=angle, motor_count=4)

        assert positions.shape == (4, 3)
        # All z = 0 (planar)
        assert np.all(positions[:, 2] == 0.0)

        # M0: front-right at 45°
        np.testing.assert_allclose(positions[0, :2], [L * np.cos(np.deg2rad(45)), L * np.sin(np.deg2rad(45))])
        # M1: front-left at 135°
        np.testing.assert_allclose(positions[1, :2], [L * np.cos(np.deg2rad(135)), L * np.sin(np.deg2rad(135))])
        # M2: rear-left at 225° = -135°
        np.testing.assert_allclose(positions[2, :2], [-L * np.cos(angle), -L * np.sin(angle)])
        # M3: rear-right at 315° = -45°
        np.testing.assert_allclose(positions[3, :2], [L * np.cos(angle), -L * np.sin(angle)])

    def test_quad_x_arm_lengths(self):
        """All motors should be exactly arm_length from origin."""
        L = 0.3
        positions = compute_motor_positions(arm_length=L, arm_angle=np.deg2rad(45), motor_count=4)
        for i in range(4):
            np.testing.assert_allclose(np.linalg.norm(positions[i]), L)

    def test_hex_x_positions(self):
        """Hex X: 6 motors evenly spaced starting from arm_angle."""
        positions = compute_motor_positions(arm_length=0.3, arm_angle=np.deg2rad(30), motor_count=6)
        assert positions.shape == (6, 3)
        # All on a circle
        for i in range(6):
            np.testing.assert_allclose(np.linalg.norm(positions[i, :2]), 0.3)

    def test_octo_positions(self):
        """8 motors: check correct count."""
        positions = compute_motor_positions(arm_length=0.3, arm_angle=0.0, motor_count=8)
        assert positions.shape == (8, 3)

    def test_angles_spaced_evenly(self):
        """Angle between adjacent motor position vectors should be 2π/count."""
        for count in [3, 4, 6, 8]:
            positions = compute_motor_positions(arm_length=0.5, arm_angle=0.0, motor_count=count)
            # Check angle between consecutive motors
            v0 = positions[0, :2]
            for i in range(1, count):
                vi = positions[i, :2]
                # Dot product
                dot = np.dot(v0, vi) / (np.linalg.norm(v0) * np.linalg.norm(vi))
                expected_cos = np.cos(i * 2 * np.pi / count)
                np.testing.assert_allclose(dot, expected_cos, atol=1e-14)
