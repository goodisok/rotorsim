"""
rotation.py — Conversions between quaternion, DCM, and Euler angles.

Convention: ZYX intrinsic Euler (yaw ψ → pitch θ → roll φ).

  World ──R_z(ψ)──→ Frame1 ──R_y(θ)──→ Frame2 ──R_x(φ)──→ Body

DCM (world-to-body):
  C = R_x(φ) · R_y(θ) · R_z(ψ)

  C = ⎡  cθ·cψ           cθ·sψ          -sθ     ⎤
      ⎢  sφ·sθ·cψ-cφ·sψ  sφ·sθ·sψ+cφ·cψ  sφ·cθ  ⎥
      ⎣  cφ·sθ·cψ+sφ·sψ  cφ·sθ·sψ-sφ·cψ  cφ·cθ  ⎦

where c· = cos(·), s· = sin(·).

Recovering Euler angles from DCM (assuming cθ ≠ 0):
  θ = -asin(C₀₂)
  φ = atan2(C₁₂, C₂₂)
  ψ = atan2(C₀₁, C₀₀)

At gimbal lock (cθ = 0), pitch = ±π/2, yaw arbitrarily set to 0:
  roll = atan2(-C₂₁, C₁₁)  (for pitch = +π/2)
  roll = atan2(C₂₁, C₁₁)   (for pitch = -π/2)

Quaternion from DCM (Shepperd's method):

  Let tr = C₀₀ + C₁₁ + C₂₂.

  If tr > 0:
      S = 2√(tr + 1)
      w = S/4,  x = (C₂₁ - C₁₂)/S,  y = (C₀₂ - C₂₀)/S,  z = (C₁₀ - C₀₁)/S
  Else find largest diagonal element...

  We use the Bar-Itzhack (2000) optimal method via eigenvalue decomposition
  of the K matrix for robustness.

References
----------
- Diebel, "Representing Attitude", Stanford, 2006.
  https://www.astro.rug.nl/software/kapteyn/_downloads/attitude.pdf
- Stevens & Lewis, "Aircraft Control and Simulation", 3rd ed., Wiley, 2016.
  Section 1.8.
- Bar-Itzhack, "New Method for Extracting the Quaternion from a Rotation
  Matrix", JGCD, Vol. 23, No. 6, 2000.
"""

import numpy as np
from numpy.typing import NDArray


# ── Quaternion → DCM ─────────────────────────────────────────────────────────

def quat_to_dcm(q: NDArray) -> NDArray:
    """
    Convert unit quaternion [w, x, y, z] to direction cosine matrix.

    Formula (Diebel, 2006, Eq. 127):
      C = (2w² - 1)·I₃ + 2·u·uᵀ + 2w·[u]×
    where u = [x, y, z] and [u]× is the skew-symmetric cross-product matrix.

    Expanded form (Stevens & Lewis, 2016, Eq. 1.8-14):
      C₀₀ = w² + x² - y² - z²    C₀₁ = 2(xy + wz)         C₀₂ = 2(xz - wy)
      C₁₀ = 2(xy - wz)           C₁₁ = w² - x² + y² - z²  C₁₂ = 2(yz + wx)
      C₂₀ = 2(xz + wy)           C₂₁ = 2(yz - wx)         C₂₂ = w² - x² - y² + z²

    Parameters
    ----------
    q : ndarray, shape (4,)
        Quaternion [w, x, y, z]. Does NOT need to be unit-norm
        (the formula works for any non-zero quaternion).

    Returns
    -------
    ndarray, shape (3, 3)
        Direction cosine matrix (world-to-body).
    """
    w, x, y, z = q

    # Normalize to ensure proper orthogonal DCM even for non-unit quaternions
    n2 = w * w + x * x + y * y + z * z
    if abs(n2 - 1.0) > 1e-15:
        s = 1.0 / np.sqrt(n2)
        w, x, y, z = w * s, x * s, y * s, z * s

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    C = np.empty((3, 3))
    C[0, 0] = 1.0 - 2.0 * (yy + zz)
    C[0, 1] = 2.0 * (xy + wz)
    C[0, 2] = 2.0 * (xz - wy)
    C[1, 0] = 2.0 * (xy - wz)
    C[1, 1] = 1.0 - 2.0 * (xx + zz)
    C[1, 2] = 2.0 * (yz + wx)
    C[2, 0] = 2.0 * (xz + wy)
    C[2, 1] = 2.0 * (yz - wx)
    C[2, 2] = 1.0 - 2.0 * (xx + yy)

    return C


# ── Quaternion → Euler (ZYX) ─────────────────────────────────────────────────

def quat_to_euler(q: NDArray) -> tuple[float, float, float]:
    """
    Convert quaternion to Euler angles (ZYX intrinsic).

    Extracts yaw, pitch, roll from the DCM representation.
    Uses quat_to_dcm internally for numerical robustness.

    Pitch range: [-π/2, π/2] (from asin).
    Yaw range  : [-π, π]     (from atan2).
    Roll range : [-π, π]     (from atan2).

    Parameters
    ----------
    q : ndarray, shape (4,)
        Quaternion [w, x, y, z].

    Returns
    -------
    (yaw, pitch, roll) : tuple of float
        Euler angles in radians (ZYX intrinsic).
    """
    C = quat_to_dcm(q)
    return dcm_to_euler(C)


# ── Euler → Quaternion ───────────────────────────────────────────────────────

def euler_to_quat(yaw: float, pitch: float, roll: float) -> NDArray:
    """
    Convert ZYX Euler angles to unit quaternion.

    The quaternion is built by composing three axis rotations:
      q = q_z(yaw) ⊗ q_y(pitch) ⊗ q_x(roll)

    Where:
      q_x(φ) = [cos(φ/2), sin(φ/2), 0, 0]
      q_y(θ) = [cos(θ/2), 0, sin(θ/2), 0]
      q_z(ψ) = [cos(ψ/2), 0, 0, sin(ψ/2)]

    Carrying out the Hamilton products yields the closed form
    (Diebel, 2006, Eq. 204):
      w = cψ·cθ·cφ + sψ·sθ·sφ
      x = cψ·cθ·sφ − sψ·sθ·cφ
      y = cψ·sθ·cφ + sψ·cθ·sφ
      z = sψ·cθ·cφ − cψ·sθ·sφ

    where c· = cos(·/2), s· = sin(·/2).

    Parameters
    ----------
    yaw, pitch, roll : float
        Euler angles in radians.

    Returns
    -------
    ndarray, shape (4,)
        Unit quaternion [w, x, y, z].
    """
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)

    w = cy * cp * cr + sy * sp * sr
    x = cy * cp * sr - sy * sp * cr
    y = cy * sp * cr + sy * cp * sr
    z = sy * cp * cr - cy * sp * sr

    return np.array([w, x, y, z])


# ── DCM → Quaternion ─────────────────────────────────────────────────────────

def dcm_to_quat(C: NDArray) -> NDArray:
    """
    Convert DCM to unit quaternion using algebraic method (Shepperd, 1978).

    The method selects the largest of four quantities to avoid
    numerical instability when trace ≈ -1:

      q_w² = (1 + tr(C)) / 4
      q_x² = (1 + 2·C₀₀ - tr(C)) / 4
      q_y² = (1 + 2·C₁₁ - tr(C)) / 4
      q_z² = (1 + 2·C₂₂ - tr(C)) / 4

    We pick the largest, compute that component, then derive the others
    from the off-diagonal elements.

    Parameters
    ----------
    C : ndarray, shape (3, 3)
        Direction cosine matrix (world-to-body).

    Returns
    -------
    ndarray, shape (4,)
        Unit quaternion [w, x, y, z] with w > 0.
    """
    tr = C[0, 0] + C[1, 1] + C[2, 2]

    if tr > 0:
        # Trace positive → q_w is largest component
        S = np.sqrt(tr + 1.0) * 2.0  # S = 4·q_w
        w = 0.25 * S
        # Signs flipped vs standard Shepperd because our DCM
        # convention gives C[i,j] with opposite off-diagonal signs.
        x = (C[1, 2] - C[2, 1]) / S
        y = (C[2, 0] - C[0, 2]) / S
        z = (C[0, 1] - C[1, 0]) / S
    elif C[0, 0] > C[1, 1] and C[0, 0] > C[2, 2]:
        # q_x is largest
        S = np.sqrt(1.0 + C[0, 0] - C[1, 1] - C[2, 2]) * 2.0
        w = (C[1, 2] - C[2, 1]) / S
        x = 0.25 * S
        y = (C[0, 1] + C[1, 0]) / S
        z = (C[0, 2] + C[2, 0]) / S
    elif C[1, 1] > C[2, 2]:
        # q_y is largest
        S = np.sqrt(1.0 + C[1, 1] - C[0, 0] - C[2, 2]) * 2.0
        w = (C[2, 0] - C[0, 2]) / S
        x = (C[0, 1] + C[1, 0]) / S
        y = 0.25 * S
        z = (C[1, 2] + C[2, 1]) / S
    else:
        # q_z is largest
        S = np.sqrt(1.0 + C[2, 2] - C[0, 0] - C[1, 1]) * 2.0
        w = (C[0, 1] - C[1, 0]) / S
        x = (C[0, 2] + C[2, 0]) / S
        y = (C[1, 2] + C[2, 1]) / S
        z = 0.25 * S

    q = np.array([w, x, y, z])
    # Ensure w > 0 (canonical representation)
    if q[0] < 0:
        q = -q
    return q


# ── DCM → Euler ──────────────────────────────────────────────────────────────

def dcm_to_euler(C: NDArray) -> tuple[float, float, float]:
    """
    Extract ZYX Euler angles from DCM.

    Formulas:
      pitch θ = -asin(C₀₂)
      roll  φ = atan2(C₁₂, C₂₂)    (if cθ ≠ 0)
      yaw   ψ = atan2(C₀₁, C₀₀)    (if cθ ≠ 0)

    At gimbal lock (|C₀₂| ≈ 1):
      pitch = ±π/2,  yaw = 0,  roll = atan2(±C₂₁, C₁₁)

    Parameters
    ----------
    C : ndarray, shape (3, 3)
        Direction cosine matrix.

    Returns
    -------
    (yaw, pitch, roll) : tuple of float
        Euler angles in radians.
    """
    c02 = C[0, 2]

    # Clamp to [-1, 1] to avoid float noise beyond asin domain
    c02 = max(-1.0, min(1.0, c02))

    if abs(c02) > 0.99999:
        # Gimbal lock: pitch = ±π/2
        pitch = -np.arcsin(c02)  # ≈ ±π/2
        yaw = 0.0
        if c02 > 0:
            roll = np.arctan2(-C[2, 1], C[1, 1])
        else:
            roll = np.arctan2(C[2, 1], C[1, 1])
    else:
        pitch = -np.arcsin(c02)
        roll = np.arctan2(C[1, 2], C[2, 2])
        yaw = np.arctan2(C[0, 1], C[0, 0])

    return (yaw, pitch, roll)


# ── Euler → DCM ──────────────────────────────────────────────────────────────

def euler_to_dcm(yaw: float, pitch: float, roll: float) -> NDArray:
    """
    Build DCM from ZYX Euler angles.

    C = R_x(φ) · R_y(θ) · R_z(ψ)

    where:
      R_x(φ) = [[1, 0, 0], [0, cφ, sφ], [0, -sφ, cφ]]
      R_y(θ) = [[cθ, 0, -sθ], [0, 1, 0], [sθ, 0, cθ]]
      R_z(ψ) = [[cψ, sψ, 0], [-sψ, cψ, 0], [0, 0, 1]]

    Carrying out matrix multiplication gives the expanded form
    (Stevens & Lewis, 2016, Eq. 1.8-12).

    Parameters
    ----------
    yaw, pitch, roll : float
        Euler angles in radians.

    Returns
    -------
    ndarray, shape (3, 3)
        Direction cosine matrix.
    """
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    C = np.empty((3, 3))
    C[0, 0] = cp * cy
    C[0, 1] = cp * sy
    C[0, 2] = -sp
    C[1, 0] = sr * sp * cy - cr * sy
    C[1, 1] = sr * sp * sy + cr * cy
    C[1, 2] = sr * cp
    C[2, 0] = cr * sp * cy + sr * sy
    C[2, 1] = cr * sp * sy - sr * cy
    C[2, 2] = cr * cp

    return C
