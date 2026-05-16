"""
quaternion.py — Quaternion algebra under the Hamiltonian convention.

Convention: scalar-first [w, x, y, z].

A unit quaternion q = cos(θ/2) + sin(θ/2)·(x·i + y·j + z·k) represents a
rotation of angle θ around axis (x, y, z).

Hamilton product (⊗):
  q ⊗ p = (q_w·p_w − q_v·p_v,   q_w·p_v + p_w·q_v + q_v × p_v)

where q_v = (q_x, q_y, q_z) is the vector part and ⊗ is the cross product.

Vector rotation:
  v' = q ⊗ [0, v] ⊗ q⁻¹

where v is a pure quaternion [0, v_x, v_y, v_z] and q⁻¹ = conj(q)/‖q‖².

References
----------
- Kuipers, "Quaternions and Rotation Sequences", Princeton University Press,
  1999.  Chapter 5: Quaternion Algebra.
- Diebel, "Representing Attitude: Euler Angles, Unit Quaternions, and Rotation
  Vectors", Stanford University, 2006.
  https://www.astro.rug.nl/software/kapteyn/_downloads/attitude.pdf
- Stevens & Lewis, "Aircraft Control and Simulation", 3rd ed., Wiley, 2016.
  Section 1.8: Quaternions.
"""

import numpy as np
from numpy.typing import NDArray


# ── Basic quaternion operations ──────────────────────────────────────────────

def quat_add(q: NDArray, p: NDArray) -> NDArray:
    """
    Component-wise addition: q + p.

    Parameters
    ----------
    q, p : ndarray, shape (4,)
        Quaternions [w, x, y, z].

    Returns
    -------
    ndarray, shape (4,)
        Component sum.
    """
    return q + p


def quat_sub(q: NDArray, p: NDArray) -> NDArray:
    """
    Component-wise subtraction: q - p.

    Parameters
    ----------
    q, p : ndarray, shape (4,)
        Quaternions [w, x, y, z].

    Returns
    -------
    ndarray, shape (4,)
        Component difference.
    """
    return q - p


def quat_conj(q: NDArray) -> NDArray:
    """
    Quaternion conjugate: q* = [w, -x, -y, -z].

    For a unit quaternion, conj(q) = q⁻¹.

    Parameters
    ----------
    q : ndarray, shape (4,)
        Quaternion [w, x, y, z].

    Returns
    -------
    ndarray, shape (4,)
        Conjugate quaternion.
    """
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_norm(q: NDArray) -> float:
    """
    Euclidean norm: ‖q‖ = sqrt(w² + x² + y² + z²).

    Parameters
    ----------
    q : ndarray, shape (4,)
        Quaternion [w, x, y, z].

    Returns
    -------
    float
        Norm of the quaternion.
    """
    return float(np.sqrt(np.dot(q, q)))


def quat_normalize(q: NDArray) -> NDArray:
    """
    Normalize to unit quaternion: q / ‖q‖.

    Parameters
    ----------
    q : ndarray, shape (4,)
        Quaternion to normalize.

    Returns
    -------
    ndarray, shape (4,)
        Unit quaternion with same rotation.

    Raises
    ------
    ValueError
        If norm is zero (degenerate quaternion).
    """
    n = quat_norm(q)
    if n < 1e-15:
        raise ValueError("Cannot normalize zero-norm quaternion")
    return q / n


def quat_inv(q: NDArray) -> NDArray:
    """
    Quaternion inverse: q⁻¹ = conj(q) / ‖q‖².

    For a unit quaternion, q⁻¹ = conj(q).

    Parameters
    ----------
    q : ndarray, shape (4,)
        Quaternion [w, x, y, z].

    Returns
    -------
    ndarray, shape (4,)
        Inverse quaternion.
    """
    n2 = np.dot(q, q)
    if n2 < 1e-30:
        raise ValueError("Cannot invert zero-norm quaternion")
    return quat_conj(q) / n2


# ── Hamilton product ─────────────────────────────────────────────────────────

def quat_mul(q: NDArray, p: NDArray) -> NDArray:
    """
    Hamilton product: q ⊗ p.

    Formula (Diebel, 2006, Eq. 35):
      q ⊗ p = [ q_w·p_w − q_v·p_v,
                q_w·p_v + p_w·q_v + q_v × p_v ]

    where q_v = (q_x, q_y, q_z) and ⊗ denotes the 3D cross product.

    The Hamilton product represents composition of rotations:
    rotate by p, then by q ≡ rotate by q ⊗ p.

    Parameters
    ----------
    q : ndarray, shape (4,)
        Left quaternion [w, x, y, z].
    p : ndarray, shape (4,)
        Right quaternion [w, x, y, z].

    Returns
    -------
    ndarray, shape (4,)
        Hamilton product q ⊗ p.
    """
    qw, qx, qy, qz = q
    pw, px, py, pz = p

    # Scalar part: q_w·p_w − q_v·p_v
    w = qw * pw - qx * px - qy * py - qz * pz

    # Vector part: q_w·p_v + p_w·q_v + q_v × p_v
    x = qw * px + pw * qx + qy * pz - qz * py
    y = qw * py + pw * qy + qz * px - qx * pz
    z = qw * pz + pw * qz + qx * py - qy * px

    return np.array([w, x, y, z])


# ── Vector rotation by quaternion ────────────────────────────────────────────

def quat_rotate(q: NDArray, v: NDArray) -> NDArray:
    """
    Rotate a 3D vector by a unit quaternion.

    Formula (Kuipers, 1999, §5.14):
      v' = q ⊗ [0, v] ⊗ q⁻¹

    The scalar part of the result is always 0 for a pure-vector rotation.
    We extract the vector part.

    Equivalent to the rotation matrix:
      v' = (2w² - 1)·v + 2(v·u)·u + 2w·(u × v)
    where q = [w, u_x, u_y, u_z].

    Parameters
    ----------
    q : ndarray, shape (4,)
        Unit quaternion representing the rotation.
    v : ndarray, shape (3,)
        Vector to rotate.

    Returns
    -------
    ndarray, shape (3,)
        Rotated vector.
    """
    # Build pure quaternion: [0, v_x, v_y, v_z]
    vq = np.array([0.0, v[0], v[1], v[2]])

    # v' = q ⊗ vq ⊗ q⁻¹
    q_inv = quat_inv(q)
    result = quat_mul(quat_mul(q, vq), q_inv)

    # Return vector part (scalar part should be ~0)
    return result[1:4]
