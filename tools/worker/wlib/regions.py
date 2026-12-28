"""Default region table + styles (the 24 Drifter regions)."""
from __future__ import annotations

# (id, name, parent, color, roughness, metalness)
_REGIONS = [
    (0, "body", None, None, 0.0, 0.0),
    (1, "coat", None, (44, 38, 36), 0.6, 0.05),
    (2, "coat_red", None, (178, 58, 51), 0.52, 0.03),
    (3, "boots", None, (74, 58, 47), 0.5, 0.05),
    (4, "boot_sole", None, (34, 27, 25), 0.7, 0.0),
    (5, "pants", None, (108, 93, 73), 0.86, 0.0),
    (6, "shirt", None, (124, 106, 92), 0.82, 0.0),
    (7, "neck", None, (176, 142, 131), 0.55, 0.0),
    (8, "face", None, (185, 152, 140), 0.55, 0.0),
    (9, "cap", None, (94, 87, 75), 0.8, 0.0),
    (10, "hair", None, (23, 17, 15), 0.42, 0.05),
    (11, "coat_trim", None, (58, 51, 48), 0.55, 0.05),
    (12, "buckle", None, (138, 122, 92), 0.45, 0.35),
    (13, "mouth", None, (58, 21, 18), 0.7, 0.0),
    (14, "teeth", None, (217, 208, 196), 0.35, 0.0),
    (15, "eyes", None, (255, 59, 47), 0.25, 0.0),
    (16, "skin_red", None, (198, 59, 52), 0.5, 0.0),
    (17, "claws", None, (21, 16, 15), 0.3, 0.1),
    (18, "glove", None, (39, 35, 33), 0.5, 0.05),
    (19, "belt", None, (125, 104, 82), 0.8, 0.0),
    (20, "patch", None, (160, 124, 111), 0.85, 0.0),
    (21, "knee_skin", None, (168, 86, 78), 0.6, 0.0),
    (22, "glove_patch", None, (176, 61, 54), 0.55, 0.0),
    (23, "patch_grey", None, (138, 128, 120), 0.85, 0.0),
    (24, "boot_lace", None, (42, 33, 29), 0.6, 0.0),
]


def default_regions():
    """Region list as stored in `.field` (id, name, parent, locked)."""
    return [{"id": rid, "name": name, "parent": parent, "locked": False} for rid, name, parent, _, _, _ in _REGIONS]


def default_styles():
    styles = {}
    for rid, _name, _parent, color, rough, metal in _REGIONS:
        if color is not None:
            styles[rid] = {"color": tuple(color), "roughness": float(rough), "metalness": float(metal)}
    return styles
