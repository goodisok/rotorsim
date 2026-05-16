"""
test_quaternion.py — Unit tests for rotorsim.math.quaternion.

Tests cover quaternion algebra under the Hamiltonian convention
(scalar-first: [w, x, y, z]).

References
----------
- Kuipers, "Quaternions and Rotation Sequences", Princeton, 1999.
- Diebel, "Representing Attitude", Stanford, 2006.
"""

import numpy as np
import pytest
from rotorsim.math.quaternion import (
    quat_add,
    quat_sub,
    quat_mul,
    quat_conj,
    quat_norm,
    quat_normalize,
    quat_inv,
    quat_rotate,
)


# ── Identity and normalization ──────────────────────────────
class TestIdentityAndNormalize:
    """Tests for identity quaternion and normalization."""

    def test_identity_norm(self):
        """Identity quaternion has norm 1."""
        q = np.array([1.0, 0.0, 0.0, 0.0])
        assert quat_norm(q) == pytest.approx(1.0)

    def test_normalize_identity(self):
        """Normalizing identity returns identity."""
        q = np.array([1.0, 0.0, 0.0, 0.0])
        qn = quat_normalize(q)
        np.testing.assert_allclose(qn, q)

    def test_normalize_scaled(self):
        """Normalize 2*q back to unit quaternion."""
        q = np.array([2.0, 0.0, 0.0, 0.0])
        qn = quat_normalize(q)
        assert quat_norm(qn) == pytest.approx(1.0)
        np.testing.assert_allclose(qn, [1.0, 0.0, 0.0, 0.0])


# ── Addition and subtraction ────────────────────────────────
class TestAddSub:
    """Component-wise addition and subtraction."""

    def test_add(self):
        result = quat_add(
            np.array([1.0, 2.0, 3.0, 4.0]),
            np.array([5.0, 6.0, 7.0, 8.0]),
        )
        np.testing.assert_allclose(result, [6.0, 8.0, 10.0, 12.0])

    def test_sub(self):
        result = quat_sub(
            np.array([5.0, 6.0, 7.0, 8.0]),
            np.array([1.0, 2.0, 3.0, 4.0]),
        )
        np.testing.assert_allclose(result, [4.0, 4.0, 4.0, 4.0])


# ── Multiplication (Hamilton product) ───────────────────────
class TestMultiplication:
    """Hamilton product: q ⊗ p = (qw·pw - qv·pv, qw·pv + pw·qv + qv × pv)."""

    def test_mul_identity_left(self):
        """q ⊗ I = q."""
        q = np.array([0.6, 0.4, -0.3, 0.5])
        q = quat_normalize(q)
        I = np.array([1.0, 0.0, 0.0, 0.0])
        result = quat_mul(I, q)
        np.testing.assert_allclose(result, q, atol=1e-15)

    def test_mul_identity_right(self):
        """I ⊗ q = q."""
        q = np.array([0.6, 0.4, -0.3, 0.5])
        q = quat_normalize(q)
        I = np.array([1.0, 0.0, 0.0, 0.0])
        result = quat_mul(q, I)
        np.testing.assert_allclose(result, q, atol=1e-15)

    def test_mul_90deg_yaw(self):
        """Two 90° yaw rotations compose to 180° yaw."""
        # 90° yaw: q = [cos(45°), 0, 0, sin(45°)] = [√2/2, 0, 0, √2/2]
        a = np.sqrt(2) / 2
        q90 = np.array([a, 0.0, 0.0, a])
        # 90° ⊗ 90° = 180°: q = [cos(90°), 0, 0, sin(90°)] = [0, 0, 0, 1]
        result = quat_mul(q90, q90)
        np.testing.assert_allclose(result, [0.0, 0.0, 0.0, 1.0], atol=1e-15)

    def test_mul_non_commutative(self):
        """Quaternion multiplication is NOT commutative."""
        q1 = np.array([0.5, 0.5, 0.5, 0.5])
        q2 = np.array([0.7, 0.1, 0.2, 0.3])
        assert not np.allclose(quat_mul(q1, q2), quat_mul(q2, q1))


# ── Conjugate, inverse ──────────────────────────────────────
class TestConjugateInverse:
    """Conjugate and inverse operations."""

    def test_conj_identity(self):
        """Conjugate of identity is identity."""
        q = np.array([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(quat_conj(q), q)

    def test_conj_flips_vector(self):
        """Conjugate negates the vector part."""
        q = np.array([0.5, 0.3, -0.2, 0.7])
        expected = np.array([0.5, -0.3, 0.2, -0.7])
        np.testing.assert_allclose(quat_conj(q), expected)

    def test_inv_times_q_equals_identity(self):
        """q⁻¹ ⊗ q = I."""
        q = np.array([0.7, 0.2, -0.3, 0.1])
        q = quat_normalize(q)
        qi = quat_inv(q)
        result = quat_mul(qi, q)
        np.testing.assert_allclose(result, [1.0, 0.0, 0.0, 0.0], atol=1e-15)


# ── Vector rotation ─────────────────────────────────────────
class TestVectorRotation:
    """
    Rotate a 3D vector v by unit quaternion q:
      v' = q ⊗ [0, v] ⊗ q⁻¹
    """

    def test_rotate_identity(self):
        """Identity quaternion does not rotate."""
        v = np.array([1.0, 2.0, 3.0])
        q = np.array([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(quat_rotate(q, v), v)

    def test_rotate_90deg_z(self):
        """90° rotation around Z axis: (1,0,0) → (0,1,0)."""
        a = np.sqrt(2) / 2
        q = np.array([a, 0.0, 0.0, a])  # 90° yaw
        v = np.array([1.0, 0.0, 0.0])
        result = quat_rotate(q, v)
        np.testing.assert_allclose(result, [0.0, 1.0, 0.0], atol=1e-15)

    def test_rotate_180deg_z(self):
        """180° around Z: (1,0,0) → (-1,0,0)."""
        q = np.array([0.0, 0.0, 0.0, 1.0])  # 180° yaw
        v = np.array([1.0, 0.0, 0.0])
        result = quat_rotate(q, v)
        np.testing.assert_allclose(result, [-1.0, 0.0, 0.0], atol=1e-15)

    def test_rotate_chain_equals_compose(self):
        """Rotating by q1 then q2 equals rotating by q2 ⊗ q1."""
        a = np.sqrt(2) / 2
        q_yaw = np.array([a, 0.0, 0.0, a])    # 90° yaw
        q_pitch = np.array([a, 0.0, a, 0.0])  # 90° pitch
        v = np.array([1.0, 0.0, 0.0])

        # Sequential: first pitch, then yaw
        v1 = quat_rotate(q_pitch, v)
        v2 = quat_rotate(q_yaw, v1)

        # Compose: q_yaw ⊗ q_pitch
        q_composed = quat_mul(q_yaw, q_pitch)
        v_composed = quat_rotate(q_composed, v)

        np.testing.assert_allclose(v2, v_composed, atol=1e-15)
