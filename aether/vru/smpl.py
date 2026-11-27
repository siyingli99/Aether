"""Minimal SMPL skeleton (numpy): rest joints, kinematic tree and forward kinematics.

Only the skeleton is needed by the VRU motion model (feet, pelvis, hands);
skinning stays in the renderer.  ``load_smpl`` reads the official
``SMPL_NEUTRAL.pkl`` without chumpy.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21])
JOINT = {"pelvis": 0, "l_hip": 1, "r_hip": 2, "spine1": 3, "l_knee": 4, "r_knee": 5, "spine2": 6,
         "l_ankle": 7, "r_ankle": 8, "spine3": 9, "l_foot": 10, "r_foot": 11, "neck": 12,
         "l_collar": 13, "r_collar": 14, "head": 15, "l_shoulder": 16, "r_shoulder": 17,
         "l_elbow": 18, "r_elbow": 19, "l_wrist": 20, "r_wrist": 21, "l_hand": 22, "r_hand": 23}
DEFAULT_PATHS = ("~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl", "data/smpl/SMPL_NEUTRAL.pkl")


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Stub
        if module.startswith("scipy.sparse"):
            return super().find_class(module, name)
        return super().find_class(module, name)


def _arr(x):
    if isinstance(x, _Stub):
        return np.asarray(x.__dict__.get("x"))
    if hasattr(x, "toarray"):
        return x.toarray()
    return np.asarray(x)


def load_smpl(path: str | None = None, betas: np.ndarray | None = None) -> np.ndarray:
    """(24, 3) rest joints of the neutral SMPL body (y up, z forward), optionally with shape ``betas``."""
    cands = [path] if path else [*DEFAULT_PATHS]
    for c in cands:
        p = Path(c).expanduser()
        if p.is_file():
            with open(p, "rb") as f:
                d = _Unpickler(f, encoding="latin1").load()
            v = _arr(d["v_template"]).astype(np.float64)
            if betas is not None:
                sd = _arr(d["shapedirs"])[:, :, :len(betas)]
                v = v + sd @ np.asarray(betas, float)
            J = _arr(d["J_regressor"]) @ v
            return J
    raise FileNotFoundError(f"SMPL_NEUTRAL.pkl not found in {cands}")


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """wxyz (..., 4) -> (..., 3, 3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()
    return np.concatenate([q[:, 3:], q[:, :3]], 1).reshape(*R.shape[:-2], 4)


def fk(rest: np.ndarray, root_q: np.ndarray, body_q: np.ndarray, trans: np.ndarray | None = None):
    """Forward kinematics.  rest (24,3); root_q (...,4); body_q (...,23,4) wxyz local rotations.

    Returns (joint positions (...,24,3), global rotations (...,24,3,3)), pelvis at ``trans``
    (or at the rest pelvis when None)."""
    lead = root_q.shape[:-1]
    R_loc = quat_to_mat(np.concatenate([root_q[..., None, :], body_q], -2))      # (...,24,3,3)
    G = np.empty_like(R_loc)
    P = np.empty((*lead, 24, 3))
    G[..., 0, :, :] = R_loc[..., 0, :, :]
    P[..., 0, :] = rest[0] if trans is None else trans
    for j in range(1, 24):
        p = PARENTS[j]
        G[..., j, :, :] = G[..., p, :, :] @ R_loc[..., j, :, :]
        P[..., j, :] = P[..., p, :] + np.einsum("...ij,j->...i", G[..., p, :, :], rest[j] - rest[p])
    return P, G


class SMPLMesh:
    """Neutral SMPL mesh (no pose blend shapes) for evaluation: sole vertices and LBS."""

    def __init__(self, path: str | None = None):
        cands = [path] if path else [*DEFAULT_PATHS]
        for c in cands:
            p = Path(c).expanduser()
            if p.is_file():
                with open(p, "rb") as f:
                    d = _Unpickler(f, encoding="latin1").load()
                break
        else:
            raise FileNotFoundError(cands)
        self.v = _arr(d["v_template"]).astype(np.float64)
        self.W = _arr(d["weights"]).astype(np.float64)
        self.J = _arr(d["J_regressor"]) @ self.v
        self.faces = _arr(d["f"]).astype(np.int64)
        y = self.v[:, 1]
        feet = self.W[:, [7, 8, 10, 11]].sum(1) > 0.5
        # sole: foot vertices within 3 cm of the lowest foot point (rest pose is flat-footed)
        self.sole = np.where(feet & (y < y[feet].min() + 0.03))[0]
        self.sole_side = (self.W[self.sole][:, [7, 10]].sum(1) > self.W[self.sole][:, [8, 11]].sum(1)).astype(int)
        self.sole_side = 1 - self.sole_side          # 0 left, 1 right

    def skin(self, P: np.ndarray, G: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """Posed vertices (subset ``idx``) for joints P (...,24,3) / rotations G (...,24,3,3)."""
        v = self.v if idx is None else self.v[idx]
        W = self.W if idx is None else self.W[idx]
        # per joint transform of rest vertex: G_j (v - J_j) + P_j
        rel = v[None, :, :] - self.J[:, None, :]                            # (24, V, 3)
        out = np.einsum("...jab,jvb->...jva", G, rel) + P[..., :, None, :]    # (...,24,V,3)
        return np.einsum("vj,...jva->...va", W, out)
