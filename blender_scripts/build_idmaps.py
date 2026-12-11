import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from run_scenes_mcp import RustBlenderMCPClient, SCENE_CONFIGS, ASSETS_DIR, RENDERS_DIR

# Gamma-invariant pure binary RGB palette (0 or 1 are identical in Linear & sRGB!)
# ID 8 (paroi / background vessel wall) uses mid-grey (0.45, 0.45, 0.45)
ID_TO_RGB = {
    1: (1.0, 0.0, 0.0),
    2: (0.0, 1.0, 0.0),
    3: (0.0, 0.0, 1.0),
    4: (1.0, 1.0, 0.0),
    5: (1.0, 0.0, 1.0),
    6: (0.0, 1.0, 1.0),
    7: (1.0, 1.0, 1.0),
    8: (0.45, 0.45, 0.45),
}

SCENE_RULES = {
    "1": {
        "frame": 48,
        "categories": {
            1: {"key": "phagocyte", "prefixes": ["Hero_Phagocyte", "Phagocyte_", "Bacillus_Ingested"]},
            2: {"key": "bacterie", "prefixes": ["Bacillus_Target", "Bacillus_Free"]},
            3: {"key": "lymphocyte", "prefixes": ["Hero_Lymphocyte", "Lymphocyte_"]},
            4: {"key": "hematie", "prefixes": ["RBC_"]},
            5: {"key": "plaquette", "prefixes": ["Platelet_"]},
            8: {"key": "paroi", "prefixes": ["Vessel_"]},
        },
    },
    "2": {
        "frame": 64,
        "categories": {
            1: {"key": "lymphocyte_b", "prefixes": ["LB_"]},
            2: {"key": "anticorps", "prefixes": ["Anticorps_"]},
            3: {"key": "antigene_diphterique", "prefixes": ["AgDiph_"]},
            4: {"key": "bacterie_diphterique", "prefixes": ["BacDiph_"]},
            5: {"key": "bacterie_tetanique", "prefixes": ["BacTet_"]},
            6: {"key": "antigene_tetanique", "prefixes": ["AgTet_"]},
            7: {"key": "hematie", "prefixes": ["RBC_"]},
            8: {"key": "paroi", "prefixes": ["Vessel_"]},
        },
    },
    "3": {
        "frame": 62,
        "categories": {
            1: {"key": "lymphocyte_t", "prefixes": ["LTc_"]},
            2: {"key": "cellule_infectee", "prefixes": ["CelluleInfectee_", "Cytoplasme_Fuite_"]},
            3: {"key": "virus", "prefixes": ["Virus_"]},
            4: {"key": "antigene_viral", "prefixes": ["AgViral_"]},
            5: {"key": "perforine", "prefixes": ["Perforine_", "Pore_Perforine_"]},
            6: {"key": "cellule_saine", "prefixes": ["CelluleSaine_"]},
            7: {"key": "hematie", "prefixes": ["RBC_"]},
            8: {"key": "paroi", "prefixes": ["Vessel_"]},
        },
    },
}


def generate_scene_idmap(scene_id):
    cfg = SCENE_CONFIGS[scene_id]
    rules = SCENE_RULES[scene_id]
    out_png = cfg["idmap_png"]
    out_json = os.path.join(RENDERS_DIR, f"scene{scene_id}_idmap.json")

    rules_json = json.dumps({str(k): v for k, v in rules["categories"].items()})
    palette_json = json.dumps({str(k): v for k, v in ID_TO_RGB.items()})

    blender_code = f"""
import bpy, json, math

rules = json.loads({rules_json!r})
palette = json.loads({palette_json!r})
out_png = {out_png!r}
out_json = {out_json!r}
W, H = 640, 360

s = bpy.context.scene
s.frame_set({rules['frame']})

# Disable DoF, Compositor, Motion Blur, Denoising & AA filter for razor-sharp 1-sample pure RGB emission!
if s.camera and s.camera.data:
    s.camera.data.dof.use_dof = False
s.use_nodes = False
s.render.use_motion_blur = False
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.cycles.samples = 1
s.cycles.use_adaptive_sampling = False
s.cycles.use_denoising = False
s.cycles.max_bounces = 0
s.cycles.filter_width = 0.01
s.view_settings.view_transform = "Standard"
s.view_settings.look = "None"
s.view_settings.exposure = 0.0
s.view_settings.gamma = 1.0

if s.world and s.world.use_nodes:
    bg = s.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0

# Create pure emission materials for each ID
emit_mats = {{}}
for cid_str, rgb in palette.items():
    m = bpy.data.materials.new(f"IDMat_{{cid_str}}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    emit_mats[cid_str] = m

# Assign ID emission materials to every mesh object
for obj in bpy.data.objects:
    if obj.type != "MESH":
        if obj.type == "LIGHT":
            obj.hide_render = True
        continue
    matched_id = None
    for cid_str, info in rules.items():
        if any(obj.name.startswith(pref) for pref in info["prefixes"]):
            matched_id = cid_str
            break
    if matched_id is None:
        obj.hide_render = True
    else:
        obj.data = obj.data.copy()
        obj.data.materials.clear()
        obj.data.materials.append(emit_mats[matched_id])

s.render.resolution_x = W
s.render.resolution_y = H
s.render.resolution_percentage = 100
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
s.render.filepath = out_png
bpy.ops.render.render(write_still=True)

# Decode pixels directly inside Blender (bottom-to-top -> flip Y to top-to-bottom!)
img = bpy.data.images.load(out_png)
raw = list(img.pixels)  # length W * H * 4

def classify_rgb(r, g, b):
    # Check mid-grey ID 8 (0.45, 0.45, 0.45 -> in sRGB ~0.698)
    if 0.18 < r < 0.85 and 0.18 < g < 0.85 and 0.18 < b < 0.85 and abs(r - g) < 0.08 and abs(g - b) < 0.08:
        return 8
    br = 1 if r > 0.5 else 0
    bg_c = 1 if g > 0.5 else 0
    bb = 1 if b > 0.5 else 0
    code = (br, bg_c, bb)
    mapping = {{
        (1, 0, 0): 1,
        (0, 1, 0): 2,
        (0, 0, 1): 3,
        (1, 1, 0): 4,
        (1, 0, 1): 5,
        (0, 1, 1): 6,
        (1, 1, 1): 7,
        (0, 0, 0): 0,
    }}
    return mapping.get(code, 0)

grid = []
counts = {{int(k): 0 for k in rules.keys()}}
sum_xy = {{int(k): [0.0, 0.0] for k in rules.keys()}}
sample_pts = {{int(k): [] for k in rules.keys()}}

for row_top in range(H):
    row_bot = (H - 1) - row_top
    base_idx = row_bot * W * 4
    for col in range(W):
        p = base_idx + col * 4
        cid = classify_rgb(raw[p], raw[p + 1], raw[p + 2])
        grid.append(cid)
        if cid in counts:
            counts[cid] += 1
            sum_xy[cid][0] += col
            sum_xy[cid][1] += row_top
            if counts[cid] % 17 == 1 and len(sample_pts[cid]) < 400:
                sample_pts[cid].append((col, row_top))

# Compute RLE [cid, run_len, cid, run_len, ...]
rle = []
if grid:
    cur = grid[0]
    run = 1
    for val in grid[1:]:
        if val == cur:
            run += 1
        else:
            rle.extend([cur, run])
            cur = val
            run = 1
    rle.extend([cur, run])

# Find best on-surface anchor point (closest pixel of that ID to its centroid) for pulsing quiz ring!
anchors = {{}}
for cid_str, info in rules.items():
    cid = int(cid_str)
    cnt = counts[cid]
    if cnt > 0:
        cx = sum_xy[cid][0] / cnt
        cy = sum_xy[cid][1] / cnt
        best_pt = min(sample_pts[cid], key=lambda pt: (pt[0] - cx) ** 2 + (pt[1] - cy) ** 2)
        anchors[info["key"]] = {{
            "id": cid,
            "pixels": cnt,
            "x_pct": round(100.0 * best_pt[0] / W, 2),
            "y_pct": round(100.0 * best_pt[1] / H, 2),
        }}

payload = {{
    "width": W,
    "height": H,
    "id_to_key": {{int(k): v["key"] for k, v in rules.items()}},
    "anchors": anchors,
    "rle": rle,
}}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(payload, f, separators=(",", ":"))

print("IDMAP_OK:", json.dumps(anchors))
"""
    mcp = RustBlenderMCPClient()
    try:
        mcp.tool("session", {"action": "launch", "headless": True, "file": cfg["blend"]})
        mcp.tool("exec", {"code": blender_code, "label": f"Build RLE IDMap Scene {scene_id}", "timeout_s": 120})
    finally:
        mcp.close()

    with open(out_json, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    all_maps = {}
    for sid in ("1", "2", "3"):
        print(f"=== Generating pixel-exact ID map for Scene {sid} ===", flush=True)
        all_maps[f"scene{sid}"] = generate_scene_idmap(sid)

    out_js = os.path.join(ASSETS_DIR, "idmaps_data.js")
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("// Auto-generated 3D Blender pixel-exact RLE hitmaps & silhouette masks (offline file:/// safe)\n")
        f.write("window.IMMUNITE_IDMAPS = ")
        json.dump(all_maps, f, separators=(",", ":"))
        f.write(";\n")
    print(f"WROTE_IDMAPS_JS: {out_js} ({os.path.getsize(out_js)} bytes)", flush=True)


if __name__ == "__main__":
    main()
