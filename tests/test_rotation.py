"""
test_rotation.py — Unit tests for rotorsim.math.rotation.

Tests all 6 conversions between quaternion, DCM, and Euler angles (ZYX).

Conventions
-----------
- Euler: ZYX intrinsic (yaw ψ → pitch θ → roll φ), radians.
- DCM:   world-to-body. v_body = C · v_world.
- Quat:  scalar-first [w, x, y, z], Hamiltonian.
"""

import numpy as np
import pytest
from rotorsim.math.rotation import (
    quat_to_dcm,
    quat_to_euler,
    dcm_to_quat,
    dcm_to_euler,
    euler_to_quat,
    euler_to_dcm,
)
from rotorsim.math.quaternion import quat_mul, quat_normalize


SQRT2_2 = np.sqrt(2) / 2  # cos(45°) and sin(45°)


# ── quat ↔ DCM ──────────────────────────────────────────────
class TestQuatDCM:
    """Round-trip: quaternion ↔ DCM."""

    def test_identity_quat_to_dcm(self):
        """Identity quaternion → identity matrix."""
        q = np.array([1.0, 0.0, 0.0, 0.0])
        C = quat_to_dcm(q)
        np.testing.assert_allclose(C, np.eye(3), atol=1e-15)

    def test_dcm_to_quat_identity(self):
        """Identity matrix → identity quaternion (w=+1)."""
        C = np.eye(3)
        q = dcm_to_quat(C)
        # Sign ambiguity: both [1,0,0,0] and [-1,0,0,0] represent identity.
        # The algorithm should pick w > 0.
        assert q[0] > 0
        np.testing.assert_allclose(np.abs(q), [1.0, 0.0, 0.0, 0.0], atol=1e-10)

    def test_quat_dcm_roundtrip(self):
        """q → DCM → q returns same rotation (up to sign)."""
        # 30° around axis [1, 1, 1]/√3
        half = np.deg2rad(30) / 2
        axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
        q = np.array([np.cos(half), *(np.sin(half) * axis)])

        C = quat_to_dcm(q)
        q2 = dcm_to_quat(C)

        # q and q2 should represent the same rotation:
        # q ⊗ q2⁻¹ should be identity (within sign), i.e. |w| ≈ 1
        from rotorsim.math.quaternion import quat_inv
        diff = quat_mul(q, quat_inv(q2))
        assert abs(diff[0]) == pytest.approx(1.0, abs=1e-10)

    def test_90deg_yaw_dcm(self):
        """90° yaw → DCM: world x-axis maps to body negative y."""
        q = np.array([SQRT2_2, 0.0, 0.0, SQRT2_2])
        C = quat_to_dcm(q)
        # C is world-to-body. C[:,0] = world x in body coords.
        # For +90° yaw, world x → body -y.
        np.testing.assert_allclose(C[:, 0], [0.0, -1.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(C[:, 1], [1.0, 0.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(C[:, 2], [0.0, 0.0, 1.0], atol=1e-15)


# ── quat ↔ Euler ────────────────────────────────────────────
class TestQuatEuler:
    """Round-trip: quaternion ↔ Euler (ZYX)."""

    def test_identity_quat_to_euler(self):
        """Identity → (0, 0, 0)."""
        q = np.array([1.0, 0.0, 0.0, 0.0])
        yaw, pitch, roll = quat_to_euler(q)
        assert yaw == pytest.approx(0.0)
        assert pitch == pytest.approx(0.0)
        assert roll == pytest.approx(0.0)

    def test_90deg_yaw(self):
        """90° yaw → Euler yaw = π/2, pitch = roll = 0."""
        q = np.array([SQRT2_2, 0.0, 0.0, SQRT2_2])
        yaw, pitch, roll = quat_to_euler(q)
        assert yaw == pytest.approx(np.pi / 2)
        assert pitch == pytest.approx(0.0, abs=1e-10)
        assert roll == pytest.approx(0.0, abs=1e-10)

    def test_90deg_pitch(self):
        """90° pitch → Euler pitch = π/2, yaw = roll = 0."""
        q = np.array([SQRT2_2, 0.0, SQRT2_2, 0.0])
        yaw, pitch, roll = quat_to_euler(q)
        assert yaw == pytest.approx(0.0, abs=1e-10)
        assert pitch == pytest.approx(np.pi / 2)
        assert roll == pytest.approx(0.0, abs=1e-10)

    def test_90deg_roll(self):
        """90° roll → Euler roll = π/2."""
        q = np.array([SQRT2_2, SQRT2_2, 0.0, 0.0])
        yaw, pitch, roll = quat_to_euler(q)
        assert yaw == pytest.approx(0.0, abs=1e-10)
        assert pitch == pytest.approx(0.0, abs=1e-10)
        assert roll == pytest.approx(np.pi / 2)

    def test_euler_quat_roundtrip(self):
        """euler → quat → euler returns same angles (no singularity)."""
        angles = (np.deg2rad(30), np.deg2rad(-15), np.deg2rad(45))
        yaw, pitch, roll = angles
        q = euler_to_quat(yaw, pitch, roll)
        y2, p2, r2 = quat_to_euler(q)
        assert y2 == pytest.approx(yaw, abs=1e-10)
        assert p2 == pytest.approx(pitch, abs=1e-10)
        assert r2 == pytest.approx(roll, abs=1e-10)

    def test_euler_to_quat_identity(self):
        """(0, 0, 0) → identity quaternion."""
        q = euler_to_quat(0.0, 0.0, 0.0)
        np.testing.assert_allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-15)


# ── euler ↔ DCM ─────────────────────────────────────────────
class TestEulerDCM:
    """Direct conversions between Euler angles and DCM."""

    def test_euler_dcm_identity(self):
        """(0, 0, 0) → identity DCM."""
        C = euler_to_dcm(0.0, 0.0, 0.0)
        np.testing.assert_allclose(C, np.eye(3), atol=1e-15)

    def test_dcm_euler_identity(self):
        """Identity DCM → (0, 0, 0)."""
        y, p, r = dcm_to_euler(np.eye(3))
        assert y == pytest.approx(0.0)
        assert p == pytest.approx(0.0)
        assert r == pytest.approx(0.0)

    def test_euler_dcm_roundtrip(self):
        """euler → dcm → euler."""
        angles = (np.deg2rad(20), np.deg2rad(-10), np.deg2rad(35))
        y, p, r = angles
        C = euler_to_dcm(y, p, r)
        y2, p2, r2 = dcm_to_euler(C)
        assert y2 == pytest.approx(y, abs=1e-10)
        assert p2 == pytest.approx(p, abs=1e-10)
        assert r2 == pytest.approx(r, abs=1e-10)

    def test_euler_dcm_vs_quat_dcm(self):
        """euler_to_dcm and quat_to_dcm(euler_to_quat(...)) match."""
        angles = (np.deg2rad(15), np.deg2rad(25), np.deg2rad(-40))
        y, p, r = angles
        C1 = euler_to_dcm(y, p, r)
        q = euler_to_quat(y, p, r)
        C2 = quat_to_dcm(q)
        np.testing.assert_allclose(C1, C2, atol=1e-14)


# ── DCM validation ──────────────────────────────────────────
class TestDCMValidation:
    """Input validation and edge cases."""

    def test_dcm_to_euler_pitch_90(self):
        """Pitch = +90° (singularity): pitch = π/2, yaw+roll ambiguous."""
        # DCM for pitch=90°, yaw=0, roll=0:
        # C = R_x(0)·R_y(π/2)·R_z(0) → C[0,2] = -sin(π/2) = -1
        C = np.array([
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        y, p, r = dcm_to_euler(C)
        assert p == pytest.approx(np.pi / 2)
        # At singularity, yaw arbitrarily set to 0
        assert y == pytest.approx(0.0, abs=1e-10)

    def test_dcm_to_euler_pitch_neg90(self):
        """Pitch = -90°: pitch = -π/2."""
        # C = R_x(0)·R_y(-π/2)·R_z(0) → C[0,2] = -sin(-π/2) = 1
        C = np.array([
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ])
        y, p, r = dcm_to_euler(C)
        assert p == pytest.approx(-np.pi / 2)

    def test_non_unit_quat_still_works(self):
        """Non-unit quaternion rotations are still correct (geometric)."""
        # A scaled quaternion represents the same rotation
        q = np.array([2.0, 0.0, 0.0, 2.0])  # 2 * [√2/2, 0, 0, √2/2]
        y, p, r = quat_to_euler(q)
        assert y == pytest.approx(np.pi / 2, abs=1e-10)
