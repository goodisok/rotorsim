"""
rotorsim.math — Mathematical foundations for 3D rotations and transformations.

Conventions
-----------
- Quaternions: Hamiltonian, scalar-first [w, x, y, z].
  q = cos(θ/2) + sin(θ/2)(x·i + y·j + z·k)
- Euler angles: ZYX intrinsic (yaw ψ → pitch θ → roll φ).
- DCM: world-to-body? See per-function docstrings for frame conventions.

References
----------
- Kuipers, "Quaternions and Rotation Sequences", Princeton, 1999.
- Diebel, "Representing Attitude: Euler Angles, Unit Quaternions, and Rotation
  Vectors", Stanford, 2006.
"""

from rotorsim.math.quaternion import (
    quat_add,
    quat_conj,
    quat_inv,
    quat_mul,
    quat_norm,
    quat_normalize,
    quat_rotate,
    quat_sub,
)
from rotorsim.math.rotation import (
    dcm_to_euler,
    dcm_to_quat,
    euler_to_dcm,
    euler_to_quat,
    quat_to_dcm,
    quat_to_euler,
)

__all__ = [
    # quaternion
    "quat_add",
    "quat_conj",
    "quat_inv",
    "quat_mul",
    "quat_norm",
    "quat_normalize",
    "quat_rotate",
    "quat_sub",
    # rotation
    "dcm_to_euler",
    "dcm_to_quat",
    "euler_to_dcm",
    "euler_to_quat",
    "quat_to_dcm",
    "quat_to_euler",
]
