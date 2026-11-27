"""Dense, photo-textured Gaussian pedestrians from BEDLAM textures.

    python -m aether.tools.bedlam_pedestrians --uv ~/.cache/phalp/3D/texture.npz \
        --bedlam ~/Projects/Datasets/BEDLAM --count 24

Each person = one BEDLAM body (skin) texture with one clothing overlay
alpha-composited on top ("clothing as texture", as in BEDLAM), mapped onto
the SMPL body through the standard SMPL UV layout (which the Meshcapade
SMPL-X UV of the overlays shares) and sampled into ``chunks x 6890``
surface-aligned Gaussian discs: 55k by default, vs the 6890 vertex-bound
Gaussians of a person reconstructed from street footage.  The Gaussians are
skinned with the barycentric blend of their triangle's SMPL weights in
DriveStudio's canonical da-pose and written in the usual ``pedestrian.pt``
format (several ``SMPLNodes`` instances posed together), so the simulator,
the AMASS motion library and Studio use them unchanged.  No SMPL-X model is
needed.

BEDLAM textures are for non-commercial research use only and must not be
redistributed; the generated assets inherit that licence (``meta.licence``).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


# ------------------------------------------------------------------ inputs
def composite(body_png: Path, overlay_png: Path | None, size: int = 2048) -> np.ndarray:
    from PIL import Image
    body = Image.open(body_png).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    tex = np.asarray(body, dtype=np.float32) / 255.0
    if overlay_png is not None:
        ov = np.asarray(Image.open(overlay_png).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS),
                        dtype=np.float32) / 255.0
        a = ov[..., 3:4]
        tex = ov[..., :3] * a + tex * (1 - a)
    return tex


class NotStreetClothing(ValueError):
    """The clothing overlay leaves the torso or the legs bare (swimwear etc.)."""


def overlay_alpha(overlay_png: Path, size: int = 512) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(overlay_png).convert("RGBA").resize((size, size)), dtype=np.float32)[..., 3:] / 255.0


def sample_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    H, W = tex.shape[:2]
    x = np.clip(uv[:, 0] * (W - 1), 0, W - 1)
    y = np.clip((1.0 - uv[:, 1]) * (H - 1), 0, H - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    tx, ty = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - tx) * (1 - ty) * tex[y0, x0] + tx * (1 - ty) * tex[y0, x1]
            + (1 - tx) * ty * tex[y1, x0] + tx * ty * tex[y1, x1])


# --------------------------------------------------------------- sampling
def sample_surface(v, f, vt, ft, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    face = rng.choice(len(f), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    pts = w[:, :1] * a[face] + w[:, 1:2] * b[face] + w[:, 2:] * c[face]
    uv = (w[:, :1] * vt[ft[face, 0]] + w[:, 1:2] * vt[ft[face, 1]] + w[:, 2:] * vt[ft[face, 2]])
    normal = cross[face] / np.linalg.norm(cross[face], axis=1, keepdims=True).clip(1e-12)
    tangent = (b - a)[face]
    tangent -= (tangent * normal).sum(1, keepdims=True) * normal
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True).clip(1e-12)
    return pts, uv, normal, tangent, float(area.sum())


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """(N, 3, 3) -> (N, 4) wxyz."""
    import torch
    from pytorch3d.transforms import matrix_to_quaternion  # type: ignore
    return matrix_to_quaternion(torch.as_tensor(R, dtype=torch.float32)).numpy()


def _quat_np(R: np.ndarray) -> np.ndarray:
    try:
        return rotmat_to_quat(R)
    except Exception:
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(R).as_quat()          # xyzw
        return np.concatenate([q[:, 3:], q[:, :3]], 1)


# ----------------------------------------------------------------- build
def load_smpl_uv(path: Path):
    """(faces (13776, 3), vt (7576, 2), ft (13776, 3)) of the standard SMPL UV
    layout (e.g. PHALP's ``texture.npz``, or an OBJ with ``f v/vt``)."""
    if path.suffix == ".npz":
        d = np.load(path)
        return d["smpl_faces"].astype(np.int64), d["vt"].astype(np.float64), d["ft"].astype(np.int64)
    vt, ft, f = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            toks = [t.split("/") for t in line.split()[1:4]]
            f.append([int(t[0]) - 1 for t in toks])
            ft.append([int(t[1]) - 1 for t in toks])
    return np.asarray(f), np.asarray(vt), np.asarray(ft)


def build_asset(uv_path: Path, body_png: Path, overlay_png: Path | None, betas: np.ndarray,
                chunks: int = 8, seed: int = 0, reference=None, drivestudio_root: Path | None = None,
                min_coverage: float = 0.85):
    """``GaussianPedestrianAsset`` with ``chunks x 6890`` textured Gaussians.

    The BEDLAM body textures use the SMPL UV layout and the clothing overlays
    the Meshcapade SMPL-X UV, which shares it for the body, so the person is
    built directly on DriveStudio's SMPL body: the surface is sampled on the
    canonical (da-pose) mesh of shape ``betas`` and every Gaussian takes the
    barycentric blend of its triangle's SMPL skinning weights."""
    import os
    import torch
    from aether.render.pedestrian_assets import SMPL_POINTS, GaussianPedestrianAsset

    rng = np.random.default_rng(seed)
    n = chunks * SMPL_POINTS
    prev = os.getcwd()
    os.chdir(str(drivestudio_root))
    try:
        from models.human_body import SMPLTemplate
        voxel_res = None
        if reference.voxel is not None:      # scenes trained with the voxel skinning field
            voxel_res = int(reference.voxel["lbs_voxel_base"].shape[-1])
        t = SMPLTemplate(smpl_model_path="smpl_models/SMPL_NEUTRAL.pkl", num_human=1,
                         init_beta=torch.as_tensor(betas, dtype=torch.float32)[None], cano_pose_type="da_pose",
                         voxel_deformer_res=voxel_res or 64, use_voxel_deformer=voxel_res is not None)
    finally:
        os.chdir(prev)
    with torch.no_grad():
        v_can, faces_model = t.get_init_vf()
    v = v_can[0].numpy().astype(np.float64)
    W_v = t._template_layer.lbs_weights.numpy().astype(np.float64)
    f, vt, ft = load_smpl_uv(uv_path)
    if not np.array_equal(np.sort(f, axis=1), np.sort(faces_model.cpu().numpy(), axis=1)):
        # same triangles, possibly another order: map by sorted vertex triplets
        key = {tuple(sorted(x)): i for i, x in enumerate(faces_model.cpu().numpy().tolist())}
        if any(tuple(sorted(x)) not in key for x in f.tolist()):
            raise ValueError("UV faces do not match the SMPL mesh")

    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    face = rng.choice(len(f), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    tri = f[face]
    pts = np.einsum("nk,nkd->nd", w, v[tri])
    uv = np.einsum("nk,nkd->nd", w, vt[ft[face]])
    W = np.einsum("nk,nkj->nj", w, W_v[tri])
    nrm = cross[face] / np.linalg.norm(cross[face], axis=1, keepdims=True).clip(1e-12)
    tan = (b - a)[face]
    tan -= (tan * nrm).sum(1, keepdims=True) * nrm
    tan /= np.linalg.norm(tan, axis=1, keepdims=True).clip(1e-12)
    quats = _quat_np(np.stack([tan, np.cross(nrm, tan), nrm], -1))
    if overlay_png is not None and min_coverage > 0:
        # street clothing covers the torso and the thighs (no swimwear, no
        # bare chests): dominant SMPL joints pelvis/spine (0, 3, 6, 9) and hips (1, 2)
        alpha = sample_texture(overlay_alpha(overlay_png), uv)[:, 0]
        dom = W.argmax(1)
        for name, joints in (("torso", (0, 3, 6, 9)), ("thighs", (1, 2))):
            m = np.isin(dom, joints)
            cov = float((alpha[m] > 0.5).mean()) if m.any() else 1.0
            if cov < min_coverage:
                raise NotStreetClothing(f"{overlay_png.name}: {name} covered {cov:.2f}")
    tex = composite(body_png, overlay_png)
    rgb = np.clip(sample_texture(tex, uv), 0, 1)
    # BEDLAM bodies are barefoot: give everyone shoes (SMPL feet joints 10/11,
    # plus the part of the ankle segments below the ankle joints)
    J = t.J_canonical[0].numpy()
    up = 1                                               # SMPL canonical y is up
    ankle_h = 0.5 * (J[7, up] + J[8, up])
    foot = (W[:, 10] + W[:, 11] > 0.5) | (((W[:, 7] + W[:, 8]) > 0.5) & (pts[:, up] < ankle_h + 0.02))
    shoe = np.array(rng.choice([[0.08, 0.08, 0.09], [0.85, 0.85, 0.83], [0.25, 0.18, 0.12], [0.15, 0.17, 0.25]]))
    rgb[foot] = shoe * (0.9 + 0.2 * rng.random((int(foot.sum()), 1)))
    # ... and hair (BEDLAM hair is separate geometry): the skull above the
    # forehead and the back of the head, short or long-ish
    head = W[:, 15] > 0.5
    hj = J[15]
    fwd = 2                                              # SMPL canonical z is forward
    long_hair = body_png.name.startswith("skin_f") and rng.random() < 0.7
    crown = pts[:, up] > hj[up] + 0.07
    back = (pts[:, fwd] < hj[fwd] - 0.02) & (pts[:, up] > hj[up] - (0.12 if long_hair else 0.0))
    hair = (head | (long_hair & (W[:, 12] > 0.5))) & (crown | back)
    hair_rgb = np.array(rng.choice([[0.05, 0.04, 0.03], [0.12, 0.08, 0.05], [0.25, 0.16, 0.09],
                                    [0.55, 0.42, 0.25], [0.02, 0.02, 0.02]]))
    rgb[hair] = hair_rgb * (0.85 + 0.3 * rng.random((int(hair.sum()), 1)))

    perm = rng.permutation(n)                     # every chunk covers the whole body
    radius = 0.8 * np.sqrt(area.sum() / n)
    g_ref = reference.gaussians
    gaussians = {
        "_means": torch.tensor(pts[perm], dtype=torch.float32),
        "_features_dc": torch.tensor(((rgb - 0.5) / SH_C0)[perm], dtype=torch.float32).reshape(
            n, *g_ref["_features_dc"].shape[1:]),
        "_features_rest": torch.zeros((n, *g_ref["_features_rest"].shape[1:]), dtype=torch.float32),
        "_opacities": torch.full((n, *g_ref["_opacities"].shape[1:]), 4.0),
        "_scales": torch.tensor(np.log(np.tile([[radius, radius, radius * 0.1]], (n, 1))), dtype=torch.float32),
        "_quats": torch.tensor(quats[perm], dtype=torch.float32),
    }
    template = {k: val.detach().cpu().clone() for k, val in reference.template.items()}
    template.update({
        "J_canonical": t.J_canonical[0].detach().cpu().clone(),
        "A0_inv": t.A0_inv[0].detach().cpu().clone(),
        "j0_t": t.j0_t[0].detach().cpu().clone(),
        "init_beta": t.init_beta[0].detach().cpu().clone(),
        "W": torch.tensor(W[perm], dtype=torch.float32).reshape(chunks, SMPL_POINTS, 24),
    })
    voxel = None
    if reference.voxel is not None:
        # SMPL weights diffused into the canonical volume (DriveStudio's voxel
        # skinning field), with a zero learned correction
        from aether.render.pedestrian_assets import VOXEL_NAMES
        vd = t.voxel_deformer
        voxel = {}
        for k in VOXEL_NAMES:
            if k == "voxel_w_correction":
                voxel[k] = torch.zeros_like(reference.voxel[k])
                continue
            val = getattr(vd, k, None)
            if val is None:
                continue
            val = val[0].detach().cpu().clone() if val.dim() > 0 and val.shape[0] == 1 else val.detach().cpu().clone()
            if k == "voxel_w_correction":
                val = torch.zeros_like(reference.voxel[k])
            voxel[k] = val
        for k, ref in reference.voxel.items():
            if k not in voxel or tuple(voxel[k].shape) != tuple(ref.shape):
                raise ValueError(f"voxel tensor {k}: built {None if k not in voxel else tuple(voxel[k].shape)}, "
                                 f"scene expects {tuple(ref.shape)}")
    size = _size_like(reference, pts.max(0) - pts.min(0))
    meta = {"source": "BEDLAM (Meshcapade body + clothing overlay textures) on SMPL",
            "body_texture": body_png.name, "clothing_overlay": overlay_png.name if overlay_png else None,
            "betas": [round(float(x), 3) for x in betas], "gaussians": n,
            "licence": "BEDLAM textures: non-commercial research only (CC BY-NC 4.0 / BEDLAM licence); do not redistribute"}
    return GaussianPedestrianAsset(gaussians, template, voxel, size, f"bedlam:{body_png.stem}", meta)


def _size_like(reference, ext: np.ndarray) -> tuple[float, float, float]:
    """Asset size in the same axis order as the reconstructed assets."""
    m = reference.gaussians["_means"].numpy()
    ref_ext = m.max(0) - m.min(0)
    ref_size = np.asarray(reference.size)
    order = [int(np.argmin(np.abs(ref_ext - s))) for s in ref_size]     # size[i] ~ extent along axis order[i]
    if sorted(order) != [0, 1, 2]:
        order = [0, 1, 2]
    return tuple(float(ext[o]) for o in order)


# ------------------------------------------------------------------ batch
# RenderPeople subjects of the BEDLAM clothing overlays that are men (the rest are women)
MALE_SUBJECTS = {"aaron", "ben", "christopher", "corey", "daniel", "elias", "eric", "ethan", "henry"}


def overlay_gender(p: Path) -> str:
    m = re.match(r"rp_([a-z]+)_", p.name)
    return "m" if m and m.group(1) in MALE_SUBJECTS else "f"


def body_gender(p: Path) -> str:
    return "m" if re.search(r"skin_m_|/male/", p.as_posix()) else "f"


def find_textures(root: Path) -> tuple[list[Path], list[Path]]:
    body = sorted(p for p in root.rglob("*.png") if "MC_texture_skintones" in p.as_posix()
                  or re.search(r"skin", p.name, re.I))
    overlay = sorted(p for p in root.rglob("*.png") if "textures_clothing" in p.as_posix()
                     and "jessica_posed_009_texture_01" not in p.name)   # known faulty (BEDLAM readme)
    return body, overlay


def main(argv=None) -> None:
    import torch  # noqa: F401
    from aether.paths import ASSETS_ROOT, DRIVESTUDIO_ROOT, use_vendored_backends
    use_vendored_backends()
    from aether.render.pedestrian_assets import GaussianPedestrianAsset

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--uv", required=True, type=Path, help="SMPL UV layout (.npz with vt/ft/smpl_faces, or .obj)")
    p.add_argument("--bedlam", required=True, type=Path, help="folder with the unpacked BEDLAM textures")
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--chunks", type=int, default=8)
    p.add_argument("--out", type=Path, default=ASSETS_ROOT / "pedestrians")
    p.add_argument("--reference", type=Path, default=None, help="an existing pedestrian asset (tensor layouts)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-previews", action="store_true")
    a = p.parse_args(argv)

    body, overlay = find_textures(a.bedlam)
    print(f"{len(body)} body textures, {len(overlay)} clothing overlays")
    if not body:
        raise SystemExit("no body textures found")
    ref_path = a.reference or next(d for d in sorted((ASSETS_ROOT / "pedestrians").iterdir())
                                   if (d / "pedestrian.pt").is_file() and not d.name.startswith("bedlam_"))
    reference = GaussianPedestrianAsset.load(ref_path)
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    bodies = rng.sample(body, min(a.count, len(body)))
    a.out.mkdir(parents=True, exist_ok=True)
    index_path = a.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else []
    for i in range(a.count):
        b = bodies[i % len(bodies)]
        same = [x for x in overlay if overlay_gender(x) == body_gender(b)]
        betas = np.zeros(10)
        betas[:2] = nrng.normal(0, 0.7, 2)
        for attempt in range(40):
            o = rng.choice(same or overlay) if overlay else None
            try:
                asset = build_asset(a.uv, b, o, betas, a.chunks, a.seed + i, reference, DRIVESTUDIO_ROOT)
                break
            except NotStreetClothing as why:
                print(f"  skip {why}")
        name = f"bedlam_{i:02d}"
        asset.save(a.out / name)
        index = [e for e in index if e["name"] != name] + [
            {"name": name, "scene": "BEDLAM", "instance": i, "visible_frames": 0,
             "size": [round(v, 3) for v in asset.size], "gaussians": asset.meta["gaussians"]}]
        print(f"{name}: {b.name} + {o.name if o else '-'} -> {a.out / name}", flush=True)
    index_path.write_text(json.dumps(sorted(index, key=lambda e: e["name"]), indent=1))
    if not a.no_previews:
        from aether.tools.pedestrian_previews import preview
        for i in range(a.count):
            preview(a.out / f"bedlam_{i:02d}")


if __name__ == "__main__":
    main()
