from pathlib import Path
import numpy as np
from PIL import Image

from tools_solver import (
    fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom, dist_to_segment,
)

# 7 Tiers (including 26.x Copper tier):
# id_prefix, legacy_tex_prefix, head_rgb, trim_rgb, metalness, emissive, roughness, seed_off
TIERS = [
    ("wooden",    "wood",      (0.58, 0.39, 0.20), (0.38, 0.24, 0.12),   0,  0, 182, 10),
    ("stone",     "stone",     (0.50, 0.51, 0.53), (0.34, 0.35, 0.37),   0,  0, 198, 20),
    ("copper",    "copper",    (0.84, 0.46, 0.26), (0.36, 0.58, 0.48), 232,  0,  58, 30),
    ("iron",      "iron",      (0.76, 0.79, 0.83), (0.48, 0.52, 0.58), 240,  0,  46, 40),
    ("golden",    "gold",      (0.97, 0.78, 0.20), (0.86, 0.56, 0.14), 245, 24,  30, 50),
    ("diamond",   "diamond",   (0.24, 0.88, 0.84), (0.14, 0.58, 0.68), 115, 42,  20, 60),
    ("netherite", "netherite", (0.28, 0.25, 0.29), (0.54, 0.38, 0.24), 236, 16,  52, 70),
]

TOOL_KINDS = ["sword", "pickaxe", "axe", "shovel", "hoe", "spear"]

SPECIAL_TOOLS = [
    # (item_id, tex_stem, kind, head_rgb, trim_rgb, metal, emissive, rough, seed)
    ("mace",            "mace",            "mace",    (0.62, 0.67, 0.76), (0.34, 0.78, 0.88), 242, 65, 38, 811),
    ("trident",         "trident",         "trident", (0.30, 0.74, 0.70), (0.82, 0.92, 0.90), 195, 58, 34, 839),
    ("shears",          "shears",          "shears",  (0.77, 0.80, 0.84), (0.54, 0.30, 0.18), 238,  0, 44, 863),
    ("flint_and_steel", "flint_and_steel", "flint",   (0.72, 0.75, 0.80), (0.22, 0.21, 0.24), 230,  0, 52, 887),
    ("brush",           "brush",           "brush",   (0.82, 0.45, 0.25), (0.88, 0.82, 0.68), 225,  0, 68, 911),
]

def item_texture_stem(tier_id: str, tex_prefix: str, kind: str) -> str:
    if tier_id == "netherite":
        return f"netherite_{kind}"
    if tier_id == "copper" or kind == "spear":
        return f"{tier_id}_{kind}"
    return f"{tex_prefix}_{kind}"

def synthesize_tool_2d_pbr(kind: str, head_rgb, trim_rgb, metal_v: int, em_v: int, rough_v: int, seed: int, res: int = 128):
    ux = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")

    # Hand-forged organic edge micro-perturbation
    wob = (fbm_2d(xx * 20.0, yy * 20.0, octaves=3, seed=seed) - 0.5) * 0.0065
    px, py = xx + wob, yy - wob

    # Diagonal coordinate u along handle->tip (bottom-left (0.14,0.86) to top-right (0.86,0.14))
    u = ((px - 0.14) + (0.86 - py)) * 0.70710678
    v = ((px - 0.14) - (0.86 - py)) * 0.70710678  # perpendicular (+ toward bottom-right)

    grain = fbm_2d(u * 28.0 + 2.0, v * 64.0 + 2.0, octaves=4, seed=seed + 13)
    patina = fbm_2d(px * 16.0, py * 16.0, octaves=4, seed=seed + 37)

    hc = np.array(head_rgb, dtype=np.float32)
    tc = np.array(trim_rgb, dtype=np.float32)
    wood_c = np.array([0.46, 0.29, 0.15], np.float32) * (0.72 + 0.46 * grain[..., None])
    leather_c = np.array([0.24, 0.16, 0.11], np.float32) * (0.76 + 0.34 * (0.5 + 0.5 * np.sin(u * 130.0))[..., None])

    in_handle = np.zeros((res, res), dtype=bool)
    in_grip = np.zeros((res, res), dtype=bool)
    in_head = np.zeros((res, res), dtype=bool)
    in_trim = np.zeros((res, res), dtype=bool)
    head_bevel = np.zeros((res, res), dtype=np.float32)

    if kind == "sword":
        in_handle = (u >= -0.02) & (u <= 0.24) & (np.abs(v) <= 0.032)
        in_grip = in_handle & (u >= 0.03) & (u <= 0.20)
        pommel = np.sqrt((u + 0.03) ** 2 + v ** 2) <= 0.052
        guard = (u >= 0.22) & (u <= 0.29) & (np.abs(v) <= 0.18 - 0.15 * np.abs(u - 0.255))
        in_trim = pommel | guard
        bw = np.where(u < 0.84, 0.072, np.clip((1.02 - u) / 0.18, 0.0, 1.0) * 0.072)
        in_head = (u >= 0.28) & (u <= 1.02) & (np.abs(v) <= bw)
        head_bevel = np.clip(1.0 - np.abs(v) / np.maximum(bw, 1e-4), 0.0, 1.0)

    elif kind == "pickaxe":
        in_handle = (u >= -0.02) & (u <= 0.82) & (np.abs(v) <= 0.034)
        in_grip = in_handle & (((u >= 0.04) & (u <= 0.24)) | ((u >= 0.48) & (u <= 0.62)))
        # Curved pickaxe arch across u ~ 0.76
        arc_u = 0.76 - 0.42 * (v ** 2) * 2.2
        arch_d = np.abs(u - arc_u)
        taper = 0.068 * np.clip(1.0 - (np.abs(v) / 0.44) ** 1.6, 0.0, 1.0)
        in_head = (np.abs(v) <= 0.43) & (arch_d <= taper)
        in_trim = (u >= 0.70) & (u <= 0.83) & (np.abs(v) <= 0.062)
        head_bevel = np.clip(1.0 - arch_d / np.maximum(taper, 1e-4), 0.0, 1.0)

    elif kind == "axe":
        in_handle = (u >= -0.02) & (u <= 0.84) & (np.abs(v) <= 0.035)
        in_grip = in_handle & (u >= 0.05) & (u <= 0.26)
        # Bearded battle/wood axe head on upper-left (-v) + poll on (+v)
        in_blade = (v <= 0.05) & (v >= -0.34) & (u >= 0.56 + 0.35 * (v + 0.16) ** 2) & (u <= 0.86 - 0.18 * v)
        in_poll = (v > 0.0) & (v <= 0.13) & (u >= 0.68) & (u <= 0.82)
        in_head = in_blade | in_poll
        in_trim = (u >= 0.66) & (u <= 0.83) & (np.abs(v) <= 0.055)
        edge_d = np.clip((v + 0.34) / 0.34, 0.0, 1.0)
        head_bevel = 0.35 + 0.65 * np.sin(edge_d * np.pi * 0.85)

    elif kind == "shovel":
        in_handle = (u >= -0.02) & (u <= 0.68) & (np.abs(v) <= 0.034)
        in_grip = in_handle & (u >= 0.02) & (u <= 0.20)
        sp_t = (u - 0.64) / 0.36
        sp_w = np.where(sp_t < 0.65, 0.14, np.clip((1.0 - sp_t) / 0.35, 0.0, 1.0) * 0.14)
        in_head = (sp_t >= 0.0) & (sp_t <= 1.0) & (np.abs(v) <= sp_w)
        in_trim = (u >= 0.60) & (u <= 0.68) & (np.abs(v) <= 0.055)
        head_bevel = np.sqrt(np.clip(1.0 - (v / np.maximum(sp_w, 1e-4)) ** 2, 0.0, 1.0))

    elif kind == "hoe":
        in_handle = (u >= -0.02) & (u <= 0.82) & (np.abs(v) <= 0.034)
        in_grip = in_handle & (u >= 0.05) & (u <= 0.24)
        arc_u = 0.77 - 0.32 * (np.minimum(v, 0.0) ** 2) * 2.4
        taper = 0.062 * np.clip(1.0 - (np.abs(v) / 0.38) ** 1.4, 0.0, 1.0)
        in_head = (v <= 0.07) & (v >= -0.37) & (np.abs(u - arc_u) <= taper)
        in_trim = (u >= 0.71) & (u <= 0.83) & (np.abs(v) <= 0.056)
        head_bevel = np.clip(1.0 - np.abs(u - arc_u) / np.maximum(taper, 1e-4), 0.0, 1.0)

    elif kind == "spear":
        in_handle = (u >= -0.04) & (u <= 0.72) & (np.abs(v) <= 0.029)
        in_grip = in_handle & (u >= 0.22) & (u <= 0.44)
        sp_t = (u - 0.68) / 0.35
        sp_w = np.where(sp_t < 0.28, (sp_t / 0.28) * 0.095, np.clip((1.0 - sp_t) / 0.72, 0.0, 1.0) * 0.095)
        in_head = (sp_t >= 0.0) & (sp_t <= 1.0) & (np.abs(v) <= sp_w)
        in_trim = ((u >= 0.63) & (u <= 0.70) & (np.abs(v) <= 0.058)) | ((u >= -0.05) & (u <= 0.01) & (np.abs(v) <= 0.042))
        head_bevel = np.clip(1.0 - np.abs(v) / np.maximum(sp_w, 1e-4), 0.0, 1.0)

    elif kind == "mace":
        in_handle = (u >= -0.02) & (u <= 0.62) & (np.abs(v) <= 0.036)
        in_grip = in_handle & (u >= 0.06) & (u <= 0.30)
        cu, cv = u - 0.76, v
        in_core = (np.abs(cu) <= 0.16) & (np.abs(cv) <= 0.16)
        flanges = ((np.abs(cu) <= 0.20) & (np.abs(cv) <= 0.06)) | ((np.abs(cu) <= 0.06) & (np.abs(cv) <= 0.20))
        in_head = in_core | flanges
        in_trim = ((np.abs(cu) <= 0.08) & (np.abs(cv) <= 0.08)) | ((u >= 0.56) & (u <= 0.63) & (np.abs(v) <= 0.06))
        head_bevel = np.clip(1.0 - np.maximum(np.abs(cu), np.abs(cv)) / 0.20, 0.0, 1.0)

    elif kind == "trident":
        in_handle = (u >= -0.04) & (u <= 0.68) & (np.abs(v) <= 0.030)
        in_grip = in_handle & (u >= 0.20) & (u <= 0.42)
        cross = (u >= 0.66) & (u <= 0.73) & (np.abs(v) <= 0.20)
        mid_p = (u >= 0.72) & (u <= 1.02) & (np.abs(v) <= 0.032 * np.clip((1.05 - u) * 3.2, 0.2, 1.0))
        side_p = (u >= 0.72) & (u <= 0.96) & (np.abs(np.abs(v) - 0.15) <= 0.028 * np.clip((0.99 - u) * 3.5, 0.2, 1.0))
        in_head = cross | mid_p
        in_trim = side_p | ((u >= 0.62) & (u <= 0.68) & (np.abs(v) <= 0.055))
        head_bevel = np.where(in_head | in_trim, 0.78, 0.0)

    elif kind == "shears":
        d_h1, _ = dist_to_segment(px, py, 0.20, 0.70, 0.44, 0.54)
        d_h2, _ = dist_to_segment(px, py, 0.30, 0.80, 0.46, 0.56)
        in_trim = (d_h1 <= 0.048) | (d_h2 <= 0.048)
        d_b1, t1 = dist_to_segment(px, py, 0.44, 0.54, 0.82, 0.14)
        d_b2, t2 = dist_to_segment(px, py, 0.46, 0.56, 0.86, 0.24)
        in_head = (d_b1 <= 0.052 * (1.0 - 0.65 * t1)) | (d_b2 <= 0.052 * (1.0 - 0.65 * t2))
        head_bevel = np.where(in_head, 0.76, 0.0)

    elif kind == "flint":
        # C-shaped forged striker steel + dark chipped flint shard
        ang = np.arctan2(py - 0.46, px - 0.44)
        rad = np.sqrt((px - 0.44) ** 2 + (py - 0.46) ** 2)
        in_head = (np.abs(rad - 0.22) <= 0.058) & (ang > -2.2) & (ang < 1.3)
        flint_d = ((px - 0.66) / 0.18) ** 2 + ((py - 0.64) / 0.15) ** 2
        in_trim = flint_d <= 1.0
        head_bevel = np.where(in_head, 1.0 - np.abs(rad - 0.22) / 0.058, np.where(in_trim, np.sqrt(np.clip(1.0 - flint_d, 0.0, 1.0)), 0.0))

    else:
        # Brush: wooden handle + copper ferrule + natural bristle tuft
        in_handle = (u >= -0.02) & (u <= 0.48) & (np.abs(v) <= 0.038)
        in_head = (u >= 0.46) & (u <= 0.62) & (np.abs(v) <= 0.068)
        br_t = (u - 0.60) / 0.36
        br_w = 0.070 + 0.055 * np.clip(br_t, 0.0, 1.0)
        in_trim = (br_t >= 0.0) & (br_t <= 1.0) & (np.abs(v) <= br_w)
        head_bevel = np.where(in_head, np.sqrt(np.clip(1.0 - (v / 0.068) ** 2, 0.0, 1.0)), 0.55)

    h_cyl = np.sqrt(np.clip(1.0 - (v / 0.038) ** 2, 0.0, 1.0))
    head_sh = hc * (0.56 + 0.56 * head_bevel[..., None]) * (0.86 + 0.24 * patina[..., None])
    trim_sh = tc * (0.62 + 0.46 * patina[..., None])

    mask = in_handle | in_head | in_trim
    rgb = np.zeros((res, res, 3), dtype=np.float32)
    rgb = np.where(in_handle[..., None], wood_c * (0.62 + 0.48 * h_cyl[..., None]), rgb)
    rgb = np.where(in_grip[..., None], leather_c * (0.65 + 0.45 * h_cyl[..., None]), rgb)
    rgb = np.where(in_head[..., None], np.clip(head_sh, 0.0, 1.0), rgb)
    rgb = np.where(in_trim[..., None], np.clip(trim_sh, 0.0, 1.0), rgb)

    height = np.zeros((res, res), dtype=np.float32)
    height = np.where(in_handle, 0.38 + h_cyl * 0.34, height)
    height = np.where(in_grip, 0.44 + h_cyl * 0.36, height)
    height = np.where(in_head, 0.50 + head_bevel * 0.46, height)
    height = np.where(in_trim, 0.58 + head_bevel * 0.30, height)

    metal = np.where(in_head, metal_v, np.where(in_trim & (metal_v > 0) & (kind not in ("shears", "flint", "brush")), metal_v, 0)).astype(np.uint8)
    emissive = np.where(in_head | (in_trim & (kind in ("mace", "trident"))), em_v, 0).astype(np.uint8)
    rough = np.where(in_head, rough_v, np.where(in_grip, 198, np.where(in_handle, 162, min(220, rough_v + 40)))).astype(np.uint8)

    rgba = np.concatenate([np.clip(np.rint(np.clip(rgb, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    norm = height_to_normal_dx(height, strength=4.0)
    mer = np.stack([metal, emissive, rough, np.full((res, res), 255, dtype=np.uint8)], axis=-1)
    return rgba, norm, mer

def synthesize_tier_3d_atlas(out_dir: Path, stem: str, head_rgb, trim_rgb, metal_v: int, em_v: int, rough_v: int, seed: int):
    # 64x64 4-quadrant PBR UV Atlas shared per material tier across its 3D attachable tools:
    # TL (0..32, 0..32): Primary tool head / blade material
    # TR (32..64, 0..32): Secondary trim / collar / guard / patina accent
    # BL (0..32, 32..64): Turned ash/walnut wooden haft
    # BR (32..64, 32..64): Cross-wrapped dark leather grip
    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    n1 = fbm_2d(xx * 18.0, yy * 18.0, octaves=4, seed=seed)
    n2 = fbm_2d(xx * 6.0, yy * 28.0, octaves=4, seed=seed + 31)

    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    bx = np.abs((xx * 4.0) % 1.0 - 0.5) * 2.0
    by = np.abs((yy * 4.0) % 1.0 - 0.5) * 2.0
    bevel = np.maximum(bx, by)

    hc = np.array(head_rgb, dtype=np.float32) * (0.76 + 0.34 * n1[..., None] + 0.16 * bevel[..., None])
    tc = np.array(trim_rgb, dtype=np.float32) * (0.74 + 0.36 * n1[..., None])
    wc = np.array([0.48, 0.31, 0.16], np.float32) * (0.74 + 0.42 * n2[..., None])
    wrap = 0.5 + 0.5 * np.sin(yy * 120.0)
    lc = np.array([0.23, 0.15, 0.11], np.float32) * (0.75 + 0.35 * wrap[..., None])

    rgb = np.zeros((s, s, 3), dtype=np.float32)
    rgb = np.where(tl[..., None], np.clip(hc, 0.0, 1.0), rgb)
    rgb = np.where(tr[..., None], np.clip(tc, 0.0, 1.0), rgb)
    rgb = np.where(bl[..., None], np.clip(wc, 0.0, 1.0), rgb)
    rgb = np.where(br[..., None], np.clip(lc, 0.0, 1.0), rgb)

    h = np.where(tl, 0.62 + 0.24 * (1.0 - bevel) + n1 * 0.08, np.where(tr, 0.58 + n1 * 0.14, np.where(bl, 0.48 + n2 * 0.16, 0.52 + wrap * 0.14)))
    m = np.where(tl, metal_v, np.where(tr, max(0, metal_v - 25), 0)).astype(np.uint8)
    e = np.where(tl, em_v, np.where(tr, em_v // 2, 0)).astype(np.uint8)
    r = np.where(tl, rough_v, np.where(tr, min(220, rough_v + 24), np.where(bl, 162, 198))).astype(np.uint8)

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1)
    norm = height_to_normal_dx(h, strength=3.8)
    mer = np.stack([m, e, r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
    save_pbr_triplet(out_dir, stem, rgba, norm, mer)

def build_3d_tool_geometries_and_attachables(pack_root: Path):
    models_dir = pack_root / "models" / "entity"
    att_dir = pack_root / "attachables"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_tools"

    # 11 Clean-room 3D Weapon & Tool Meshes (vertical Y-axis haft from y=0..18+, forged 3D heads with subtle micro-jitter)
    geo_defs = {
        "sword": [
            {"name": "haft", "cubes": [
                {"origin": [-0.85, 0.0, -0.85], "size": [1.7, 1.3, 1.7], "uv": [32, 0]},
                {"origin": [-0.65, 1.2, -0.65], "size": [1.3, 4.4, 1.3], "uv": [32, 32]},
                {"origin": [-3.2, 5.4, -0.95],  "size": [6.4, 1.2, 1.9], "uv": [32, 0]}
            ]},
            {"name": "blade", "rot": [0.0, 0.6, 0.0], "cubes": [
                {"origin": [-1.35, 6.5, -0.45], "size": [2.7, 11.2, 0.9], "uv": [0, 0]},
                {"origin": [-0.95, 17.6, -0.35],"size": [1.9, 2.2, 0.7],  "uv": [0, 0]},
                {"origin": [-0.45, 7.2, -0.62], "size": [0.9, 9.2, 1.24], "uv": [32, 0]}
            ]}
        ],
        "pickaxe": [
            {"name": "haft", "cubes": [
                {"origin": [-0.7, 0.0, -0.7],  "size": [1.4, 14.8, 1.4], "uv": [0, 32]},
                {"origin": [-0.8, 1.6, -0.8],  "size": [1.6, 4.2, 1.6],  "uv": [32, 32]},
                {"origin": [-1.15, 12.2, -1.15],"size": [2.3, 2.4, 2.3], "uv": [32, 0]}
            ]},
            {"name": "pick_left", "piv": [-1.0, 13.4, 0.0], "rot": [0.0, 0.0, 14.5], "cubes": [
                {"origin": [-6.6, 12.6, -0.85], "size": [5.8, 1.6, 1.7], "uv": [0, 0]}
            ]},
            {"name": "pick_right", "piv": [1.0, 13.4, 0.0], "rot": [0.0, 0.0, -14.5], "cubes": [
                {"origin": [0.8, 12.6, -0.85],  "size": [5.8, 1.6, 1.7], "uv": [0, 0]}
            ]}
        ],
        "axe": [
            {"name": "haft", "cubes": [
                {"origin": [-0.7, 0.0, -0.7],   "size": [1.4, 15.0, 1.4], "uv": [0, 32]},
                {"origin": [-0.82, 1.5, -0.82], "size": [1.64, 4.4, 1.64],"uv": [32, 32]},
                {"origin": [-1.1, 11.2, -1.1],  "size": [2.2, 3.2, 2.2],  "uv": [32, 0]}
            ]},
            {"name": "axe_bit", "piv": [-1.0, 12.8, 0.0], "rot": [0.0, 1.2, -4.0], "cubes": [
                {"origin": [-4.8, 9.8, -0.65],  "size": [4.0, 5.2, 1.3],  "uv": [0, 0]},
                {"origin": [-5.6, 9.2, -0.40],  "size": [1.2, 6.2, 0.8],  "uv": [0, 0]},
                {"origin": [0.9, 11.6, -0.75],  "size": [1.5, 2.4, 1.5],  "uv": [32, 0]}
            ]}
        ],
        "shovel": [
            {"name": "haft", "cubes": [
                {"origin": [-1.3, 0.0, -0.75], "size": [2.6, 1.2, 1.5],  "uv": [32, 32]},
                {"origin": [-0.68, 1.1, -0.68],"size": [1.36, 10.6, 1.36],"uv": [0, 32]},
                {"origin": [-0.95, 11.2, -0.95],"size": [1.9, 1.6, 1.9], "uv": [32, 0]}
            ]},
            {"name": "spade", "piv": [0.0, 12.6, 0.0], "rot": [5.5, 0.0, 0.0], "cubes": [
                {"origin": [-2.3, 12.5, -0.45], "size": [4.6, 5.0, 0.9], "uv": [0, 0]},
                {"origin": [-1.5, 17.3, -0.38], "size": [3.0, 1.4, 0.76],"uv": [0, 0]}
            ]}
        ],
        "hoe": [
            {"name": "haft", "cubes": [
                {"origin": [-0.68, 0.0, -0.68], "size": [1.36, 14.8, 1.36],"uv": [0, 32]},
                {"origin": [-0.8, 1.6, -0.8],   "size": [1.6, 4.0, 1.6],   "uv": [32, 32]},
                {"origin": [-1.05, 12.4, -1.05],"size": [2.1, 2.1, 2.1],   "uv": [32, 0]}
            ]},
            {"name": "hoe_tine", "piv": [-1.0, 13.5, 0.0], "rot": [0.0, 0.0, 12.0], "cubes": [
                {"origin": [-5.8, 12.7, -0.75], "size": [5.0, 1.5, 1.5], "uv": [0, 0]}
            ]}
        ],
        "spear": [
            {"name": "haft", "cubes": [
                {"origin": [-0.85, -3.0, -0.85],"size": [1.7, 1.6, 1.7],  "uv": [32, 0]},
                {"origin": [-0.62, -1.5, -0.62],"size": [1.24, 17.5, 1.24],"uv": [0, 32]},
                {"origin": [-0.76, 4.5, -0.76], "size": [1.52, 5.2, 1.52],"uv": [32, 32]},
                {"origin": [-0.95, 15.6, -0.95],"size": [1.9, 1.8, 1.9],  "uv": [32, 0]}
            ]},
            {"name": "spearhead", "piv": [0.0, 17.2, 0.0], "rot": [0.0, 0.8, 0.0], "cubes": [
                {"origin": [-1.45, 17.2, -0.48],"size": [2.9, 4.6, 0.96], "uv": [0, 0]},
                {"origin": [-0.85, 21.6, -0.38],"size": [1.7, 2.6, 0.76], "uv": [0, 0]}
            ]}
        ],
        "mace": [
            {"name": "haft", "cubes": [
                {"origin": [-0.8, 0.0, -0.8],   "size": [1.6, 11.4, 1.6], "uv": [0, 32]},
                {"origin": [-0.95, 2.0, -0.95], "size": [1.9, 4.6, 1.9],  "uv": [32, 32]}
            ]},
            {"name": "heavy_core", "piv": [0.0, 14.0, 0.0], "rot": [0.0, 4.5, 0.0], "cubes": [
                {"origin": [-2.6, 11.4, -2.6],  "size": [5.2, 5.2, 5.2],  "uv": [0, 0]},
                {"origin": [-3.2, 12.6, -0.8],  "size": [6.4, 2.8, 1.6],  "uv": [32, 0]},
                {"origin": [-0.8, 12.6, -3.2],  "size": [1.6, 2.8, 6.4],  "uv": [32, 0]}
            ]}
        ],
        "trident": [
            {"name": "haft", "cubes": [
                {"origin": [-0.65, -3.0, -0.65],"size": [1.3, 18.2, 1.3], "uv": [0, 32]},
                {"origin": [-0.82, 4.0, -0.82], "size": [1.64, 5.0, 1.64],"uv": [32, 32]},
                {"origin": [-3.4, 14.8, -0.85], "size": [6.8, 1.3, 1.7],  "uv": [0, 0]}
            ]},
            {"name": "prongs", "cubes": [
                {"origin": [-0.55, 16.0, -0.55],"size": [1.1, 6.4, 1.1],  "uv": [32, 0]},
                {"origin": [-3.2, 16.0, -0.50], "size": [1.0, 5.2, 1.0],  "uv": [32, 0]},
                {"origin": [2.2, 16.0, -0.50],  "size": [1.0, 5.2, 1.0],  "uv": [32, 0]}
            ]}
        ],
        "shears": [
            {"name": "handles", "cubes": [
                {"origin": [-2.1, 0.0, -0.6], "size": [1.6, 4.6, 1.2], "uv": [32, 32]},
                {"origin": [0.5, 0.0, -0.6],  "size": [1.6, 4.6, 1.2], "uv": [32, 32]},
                {"origin": [-1.2, 4.2, -0.8], "size": [2.4, 1.4, 1.6], "uv": [32, 0]}
            ]},
            {"name": "blade_l", "piv": [-0.5, 5.2, 0.0], "rot": [0.0, 0.0, -9.0], "cubes": [
                {"origin": [-1.4, 5.2, -0.55], "size": [1.3, 6.4, 0.5], "uv": [0, 0]}
            ]},
            {"name": "blade_r", "piv": [0.5, 5.2, 0.0], "rot": [0.0, 0.0, 9.0], "cubes": [
                {"origin": [0.1, 5.2, 0.05],   "size": [1.3, 6.4, 0.5], "uv": [0, 0]}
            ]}
        ],
        "flint": [
            {"name": "striker", "cubes": [
                {"origin": [-2.4, 1.5, -0.6], "size": [1.3, 5.4, 1.2], "uv": [0, 0]},
                {"origin": [-2.2, 6.4, -0.6], "size": [3.2, 1.2, 1.2], "uv": [0, 0]},
                {"origin": [-2.2, 0.8, -0.6], "size": [3.2, 1.2, 1.2], "uv": [0, 0]},
                {"origin": [0.2, 2.0, -1.1],  "size": [2.6, 3.6, 2.2], "uv": [32, 0]}
            ]}
        ],
        "brush": [
            {"name": "brush_body", "cubes": [
                {"origin": [-0.7, 0.0, -0.7], "size": [1.4, 6.4, 1.4], "uv": [0, 32]},
                {"origin": [-1.1, 6.2, -0.85],"size": [2.2, 2.2, 1.7], "uv": [0, 0]},
                {"origin": [-1.5, 8.3, -0.95],"size": [3.0, 3.8, 1.9], "uv": [32, 0]}
            ]}
        ]
    }

    for kind, parts in geo_defs.items():
        bones = [{"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"}]
        for p in parts:
            b = {
                "name": p["name"],
                "parent": "root_item",
                "pivot": p.get("piv", [0.0, 6.0, 0.0]),
                "cubes": p["cubes"]
            }
            if "rot" in p:
                b["rotation"] = p["rot"]
            bones.append(b)

        write_json_nobom(models_dir / f"mifjpn_tool_{kind}.geo.json", {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": f"geometry.mifjpn.tool_{kind}",
                    "texture_width": 64,
                    "texture_height": 64,
                    "visible_bounds_width": 3,
                    "visible_bounds_height": 3,
                    "visible_bounds_offset": [0, 0.75, 0]
                },
                "bones": bones
            }]
        })

    write_json_nobom(pack_root / "animations" / "mifjpn_tools_3d.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.tool.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.6, -2.6, -1.5],
                        "rotation": [16.0, -22.0, -6.0],
                        "scale": 0.86
                    }
                }
            },
            "animation.mifjpn.tool.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, -0.5, -1.0],
                        "rotation": [82.0, 0.0, 0.0],
                        "scale": 0.85
                    }
                }
            }
        }
    })

    # Generate 7 tier 3D atlases + 42 tiered tool attachables
    for tier_id, _, h_rgb, t_rgb, mv, ev, rv, s_off in TIERS:
        atlas_stem = f"tier3d_{tier_id}"
        synthesize_tier_3d_atlas(ent_tex_dir, atlas_stem, h_rgb, t_rgb, mv, ev, rv, 1000 + s_off)
        for kind in TOOL_KINDS:
            item_id = f"{tier_id}_{kind}"
            write_json_nobom(att_dir / f"{item_id}.attachable.json", {
                "format_version": "1.10.0",
                "minecraft:attachable": {
                    "description": {
                        "identifier": f"minecraft:{item_id}",
                        "materials": {
                            "default": "entity_alphatest",
                            "enchanted": "entity_alphatest_glint"
                        },
                        "textures": {
                            "default": f"textures/entity/mifjpn_tools/{atlas_stem}",
                            "enchanted": "textures/misc/enchanted_item_glint"
                        },
                        "geometry": {
                            "default": f"geometry.mifjpn.tool_{kind}"
                        },
                        "animations": {
                            "fp_hold": "animation.mifjpn.tool.first_person",
                            "tp_hold": "animation.mifjpn.tool.third_person"
                        },
                        "scripts": {
                            "animate": [
                                {"fp_hold": "c.is_first_person"},
                                {"tp_hold": "!c.is_first_person"}
                            ]
                        },
                        "render_controllers": ["controller.render.default"]
                    }
                }
            })

    # Generate 5 special tool 3D atlases & attachables
    for item_id, _, kind, h_rgb, t_rgb, mv, ev, rv, seed in SPECIAL_TOOLS:
        atlas_stem = f"special3d_{item_id}"
        synthesize_tier_3d_atlas(ent_tex_dir, atlas_stem, h_rgb, t_rgb, mv, ev, rv, seed + 400)
        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_tools/{atlas_stem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": f"geometry.mifjpn.tool_{kind}"
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.tool.first_person",
                        "tp_hold": "animation.mifjpn.tool.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })

def build_all_tool_items_and_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    k_idx = {k: i * 11 for i, k in enumerate(TOOL_KINDS)}
    for tier_id, tex_pre, h_rgb, t_rgb, mv, ev, rv, s_off in TIERS:
        for kind in TOOL_KINDS:
            stem = item_texture_stem(tier_id, tex_pre, kind)
            rgba, norm, mer = synthesize_tool_2d_pbr(kind, h_rgb, t_rgb, mv, ev, rv, 200 + s_off + k_idx[kind], res=128)
            save_pbr_triplet(items_dir, stem, rgba, norm, mer)

    for item_id, tex_stem, kind, h_rgb, t_rgb, mv, ev, rv, seed in SPECIAL_TOOLS:
        rgba, norm, mer = synthesize_tool_2d_pbr(kind, h_rgb, t_rgb, mv, ev, rv, seed, res=128)
        save_pbr_triplet(items_dir, tex_stem, rgba, norm, mer)

    # Pack Icon: Crossed Diamond Pickaxe, Copper Axe & Netherite Sword heraldic forge crest
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    bg = (
        np.array([0.06, 0.08, 0.13], np.float32) * (1.0 - np.clip(r * 0.58, 0.0, 0.74))[..., None]
        + np.array([0.14, 0.38, 0.52], np.float32) * np.exp(-(r ** 2) * 2.3)[..., None] * 0.62
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.36, 0.86, 0.84], np.float32), bg)
    canvas = bg.copy()

    showcase = [
        (Image.open(items_dir / "copper_axe.png").convert("RGBA").transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((88, 88), Image.Resampling.LANCZOS), 4, 24),
        (Image.open(items_dir / "diamond_pickaxe.png").convert("RGBA").resize((88, 88), Image.Resampling.LANCZOS), 36, 24),
        (Image.open(items_dir / "netherite_sword.png").convert("RGBA").rotate(45.0, Image.Resampling.BICUBIC).resize((98, 98), Image.Resampling.LANCZOS), 15, 14),
    ]
    for im, ox, oy in showcase:
        sp = np.array(im, dtype=np.float32) / 255.0
        sz = sp.shape[0]
        fg_a = sp[..., 3:4]
        sub = canvas[oy:oy + sz, ox:ox + sz]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - fg_a) + sp[..., :3] * fg_a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8, mode="RGBA").save(pack_root / "pack_icon.png", format="PNG", compress_level=5)
