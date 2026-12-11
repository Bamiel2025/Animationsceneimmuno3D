import bpy
import bmesh
import math
import random
from mathutils import Vector, Euler, noise

# ==============================================================================
# SCENE 3: CELLULAR IMMUNITY — CYTOTOXIC T LYMPHOCYTE (LTc) & 2-STAGE VIRAL LYSIS
# Sequence 1 (Frames 1..68):
#   - LTc recognizes viral antigens on the infected cell via TCR (direct contact)
#   - Cytolytic perforin granules fire across the synapse and open 5 circular pores
#   - Initial cytoplasm droplets begin leaking at HERO_FRAME = 62
# Sequence 2 (Frames 69..160):
#   - Active cytoplasm drainage streaming through the 5 membrane perforations
#   - Infected cell deflates, collapses, fragments & dissolves completely (frames 108..148)
#   - LTc detaches (frames 108..160) while the healthy uninfected cell remains spared
# ==============================================================================

RANDOM_SEED = 303
FRAME_START = 1
FRAME_END = 160
FPS = 24
HERO_FRAME = 62

# 6 subtle transmembrane pore normals on the front-left / front-center membrane facing camera & LTc
PORE_DIRS = [
    Vector((-0.60, -0.76, +0.25)).normalized(),
    Vector((-0.73, -0.67, -0.09)).normalized(),
    Vector((-0.54, -0.79, -0.30)).normalized(),
    Vector((-0.26, -0.91, +0.32)).normalized(),
    Vector((-0.22, -0.94, -0.26)).normalized(),
    Vector((-0.44, -0.89, +0.06)).normalized(),
]
PORE_SCALES = [1.05, 0.92, 0.85, 0.98, 0.78, 0.70]


def reset_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for block_coll in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.curves,
        bpy.data.collections,
    ):
        for block in list(block_coll):
            if block.users == 0:
                block_coll.remove(block)


def ensure_collection(name):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def link_to_collection(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)


def set_smooth(obj, subsurf_render=0, subsurf_view=0):
    if obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if subsurf_render > 0:
            mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
            mod.levels = min(subsurf_view, subsurf_render)
            mod.render_levels = subsurf_render


def set_input(node, candidates, value):
    if isinstance(candidates, str):
        candidates = [candidates]
    for name in candidates:
        if name in node.inputs:
            node.inputs[name].default_value = value
            return node.inputs[name]
    return None


def set_fast_sss(bsdf):
    if hasattr(bsdf, "subsurface_method"):
        for method in ("BURLEY", "CHRISTENSEN_BURLEY"):
            try:
                bsdf.subsurface_method = method
                return
            except Exception:
                pass


def keyframe_alpha(bsdf, keys):
    alpha_sock = bsdf.inputs.get("Alpha")
    if alpha_sock is None:
        return
    for frame, val in keys:
        alpha_sock.default_value = val
        alpha_sock.keyframe_insert(data_path="default_value", frame=frame)


def keyframe_hide_render(obj, hide_frame=148):
    obj.hide_render = False
    obj.keyframe_insert(data_path="hide_render", frame=FRAME_START)
    obj.keyframe_insert(data_path="hide_render", frame=hide_frame - 1)
    obj.hide_render = True
    obj.keyframe_insert(data_path="hide_render", frame=hide_frame)


VESSEL_RADIUS = 3.32


def vessel_center(y):
    u = max(0.0, y - 2.0)
    return Vector((-0.042 * (u ** 1.50), y, 0.024 * (u ** 1.48)))


def vessel_frame(y):
    eps = 0.05
    t = (vessel_center(y + eps) - vessel_center(y - eps)).normalized()
    right = t.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(t).normalized()
    return vessel_center(y), right, up, t


# ==============================================================================
# MATERIALS
# ==============================================================================

def create_tissue_wall_material():
    mat = bpy.data.materials.new("Mat_Endothelium")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.4, 0.55, 1.4)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "SMOOTH_F1"
    if "Smoothness" in vor.inputs:
        vor.inputs["Smoothness"].default_value = 0.65
    vor.inputs["Scale"].default_value = 3.4
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.elements[0].color = (0.16, 0.014, 0.024, 1.0)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.026, 0.002, 0.006, 1.0)
    nt.links.new(vor.outputs["Distance"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    hramp = nt.nodes.new("ShaderNodeValToRGB")
    hramp.color_ramp.interpolation = "EASE"
    hramp.color_ramp.elements[0].color = (1, 1, 1, 1)
    hramp.color_ramp.elements[1].position = 0.72
    hramp.color_ramp.elements[1].color = (0, 0, 0, 1)
    nt.links.new(vor.outputs["Distance"], hramp.inputs["Fac"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.06
    nt.links.new(hramp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_input(bsdf, ["Roughness"], 0.25)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.28)
    set_input(bsdf, ["Subsurface Radius"], (0.9, 0.14, 0.14))
    set_input(bsdf, ["Subsurface Scale"], 0.14)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.62)
    set_input(bsdf, ["Coat Roughness"], 0.08)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_ltc_material():
    """Electric cyan-turquoise opalescent microvillous Cytotoxic T Lymphocyte membrane."""
    mat = bpy.data.materials.new("Mat_Lymphocyte_T_Cytotoxic")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.46
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].position = 0.06
    ramp.color_ramp.elements[0].color = (0.08, 0.56, 0.64, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.55)
    e_mid.color = (0.28, 0.82, 0.86, 1.0)
    ramp.color_ramp.elements[-1].position = 0.88
    ramp.color_ramp.elements[-1].color = (0.88, 1.0, 0.99, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 28.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.025
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_input(bsdf, ["Roughness"], 0.30)
    set_input(bsdf, ["Transmission Weight", "Transmission"], 0.30)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.50)
    set_input(bsdf, ["Subsurface Radius"], (0.25, 0.85, 0.90))
    set_input(bsdf, ["Subsurface Scale"], 0.16)
    set_input(bsdf, ["Sheen Weight", "Sheen"], 0.85)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.45)
    set_input(bsdf, ["Coat Roughness"], 0.11)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_infected_cell_material():
    """Distressed semi-translucent host cell membrane that dissolves to Alpha=0 during final lysis."""
    mat = bpy.data.materials.new("Mat_Infected_Cell")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 10.0
    ns.inputs["Detail"].default_value = 6.0
    ns.inputs["Distortion"].default_value = 0.8
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.10
    ramp.color_ramp.elements[0].color = (0.44, 0.24, 0.46, 1.0)
    e2 = ramp.color_ramp.elements.new(0.58)
    e2.color = (0.68, 0.44, 0.58, 1.0)
    ramp.color_ramp.elements[-1].position = 0.90
    ramp.color_ramp.elements[-1].color = (0.90, 0.72, 0.80, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.04
    nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_input(bsdf, ["Roughness"], 0.30)
    set_input(bsdf, ["IOR"], 1.36)
    set_input(bsdf, ["Transmission Weight", "Transmission"], 0.44)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.40)
    set_input(bsdf, ["Subsurface Radius"], (0.75, 0.45, 0.65))
    set_input(bsdf, ["Subsurface Scale"], 0.16)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.42)
    set_input(bsdf, ["Coat Roughness"], 0.14)
    keyframe_alpha(bsdf, [(1, 1.0), (108, 1.0), (128, 0.42), (146, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_healthy_cell_material():
    """Living, healthy warm rose-peach epithelial host cell spared by LTc."""
    mat = bpy.data.materials.new("Mat_Healthy_Cell")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.44
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = (0.76, 0.36, 0.38, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.55)
    e_mid.color = (0.92, 0.58, 0.56, 1.0)
    ramp.color_ramp.elements[-1].position = 0.90
    ramp.color_ramp.elements[-1].color = (1.0, 0.88, 0.86, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "SMOOTH_F1"
    if "Smoothness" in vor.inputs:
        vor.inputs["Smoothness"].default_value = 0.6
    vor.inputs["Scale"].default_value = 14.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.025
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_input(bsdf, ["Roughness"], 0.30)
    set_input(bsdf, ["Transmission Weight", "Transmission"], 0.18)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.65)
    set_input(bsdf, ["Subsurface Radius"], (1.0, 0.48, 0.42))
    set_input(bsdf, ["Subsurface Scale"], 0.18)
    set_input(bsdf, ["Sheen Weight", "Sheen"], 0.65)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.42)
    set_input(bsdf, ["Coat Roughness"], 0.12)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_virus_material():
    mat = bpy.data.materials.new("Mat_Virus_Capsid")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)
    set_input(bsdf, ["Base Color"], (0.32, 0.88, 0.12, 1.0))
    set_input(bsdf, ["Roughness"], 0.18)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.35)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.55)
    set_input(bsdf, ["Emission Color"], (0.38, 0.95, 0.15, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.45)
    keyframe_alpha(bsdf, [(1, 1.0), (118, 1.0), (146, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_viral_antigen_material():
    mat = bpy.data.materials.new("Mat_Viral_Antigen")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (0.72, 1.0, 0.12, 1.0))
    set_input(bsdf, ["Roughness"], 0.18)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.55)
    set_input(bsdf, ["Emission Color"], (0.75, 1.0, 0.15, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.55)
    keyframe_alpha(bsdf, [(1, 1.0), (108, 1.0), (128, 0.42), (146, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_tcr_receptor_material():
    mat = bpy.data.materials.new("Mat_TCR_Receptor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (0.12, 0.86, 0.96, 1.0))
    set_input(bsdf, ["Metallic"], 0.15)
    set_input(bsdf, ["Roughness"], 0.18)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.55)
    set_input(bsdf, ["Emission Color"], (0.15, 0.88, 1.0, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.28)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_perforin_material():
    mat = bpy.data.materials.new("Mat_Perforin_Granule")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (1.0, 0.45, 0.06, 1.0))
    set_input(bsdf, ["Roughness"], 0.15)
    set_input(bsdf, ["Emission Color"], (1.0, 0.48, 0.08, 1.0))
    set_input(bsdf, ["Emission Strength"], 2.20)
    keyframe_alpha(bsdf, [(1, 1.0), (112, 1.0), (140, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_pore_ring_material():
    """Subtle biological copper-rose poly-perforin transmembrane collar integrated in the lipid bilayer."""
    mat = bpy.data.materials.new("Mat_Pore_Ring")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)
    set_input(bsdf, ["Base Color"], (0.74, 0.34, 0.28, 1.0))
    set_input(bsdf, ["Roughness"], 0.26)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.45)
    set_input(bsdf, ["Subsurface Radius"], (0.9, 0.35, 0.30))
    set_input(bsdf, ["Subsurface Scale"], 0.06)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.55)
    set_input(bsdf, ["Coat Roughness"], 0.10)
    set_input(bsdf, ["Emission Color"], (0.92, 0.42, 0.16, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.28)
    keyframe_alpha(bsdf, [(1, 1.0), (118, 1.0), (144, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_pore_hole_material():
    """Deep dark purple-black lumen core inside each circular perforation pore."""
    mat = bpy.data.materials.new("Mat_Pore_Hole")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (0.012, 0.003, 0.020, 1.0))
    set_input(bsdf, ["Roughness"], 0.90)
    set_input(bsdf, ["Specular IOR Level", "Specular"], 0.05)
    keyframe_alpha(bsdf, [(1, 1.0), (118, 1.0), (144, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_cytoplasm_leak_material():
    """Fine, translucent viscous cytoplasm fluid seeping out of the membrane micro-pores."""
    mat = bpy.data.materials.new("Mat_Cytoplasm_Leak")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)
    set_input(bsdf, ["Base Color"], (0.74, 0.42, 0.88, 1.0))
    set_input(bsdf, ["Roughness"], 0.14)
    set_input(bsdf, ["IOR"], 1.36)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.42)
    set_input(bsdf, ["Subsurface Radius"], (0.85, 0.42, 0.95))
    set_input(bsdf, ["Subsurface Scale"], 0.07)
    set_input(bsdf, ["Transmission Weight", "Transmission"], 0.56)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.75)
    set_input(bsdf, ["Coat Roughness"], 0.08)
    set_input(bsdf, ["Emission Color"], (0.72, 0.34, 0.88, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.18)
    keyframe_alpha(bsdf, [(1, 1.0), (124, 1.0), (152, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_rbc_material():
    mat = bpy.data.materials.new("Mat_RBC")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)
    set_input(bsdf, ["Base Color"], (0.50, 0.018, 0.020, 1.0))
    set_input(bsdf, ["Roughness"], 0.23)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.65)
    set_input(bsdf, ["Subsurface Radius"], (1.3, 0.15, 0.09))
    set_input(bsdf, ["Subsurface Scale"], 0.15)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_nucleus_material(name, col, emit=0.25, fade=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (*col, 1.0))
    set_input(bsdf, ["Roughness"], 0.40)
    set_input(bsdf, ["Emission Color"], (*col, 1.0))
    set_input(bsdf, ["Emission Strength"], emit)
    if fade:
        keyframe_alpha(bsdf, [(1, 1.0), (108, 1.0), (128, 0.42), (146, 0.0)])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ==============================================================================
# GEOMETRY BUILDERS
# ==============================================================================

def build_vessel_tunnel(coll, mat_endo):
    bm = bmesh.new()
    n_rings, n_seg = 100, 52
    y_min, y_max = -11.0, 22.0
    rings = []
    for i in range(n_rings):
        y = y_min + (i / (n_rings - 1)) * (y_max - y_min)
        c, right, up, _ = vessel_frame(y)
        taper = 1.0 if y <= 19.5 else max(0.04, math.cos(((y - 19.5) / (y_max - 19.5)) * math.pi * 0.48))
        ring = []
        for j in range(n_seg):
            th = (2.0 * math.pi * j) / n_seg
            r = (VESSEL_RADIUS + 0.08 * math.sin(0.45 * y) + 0.05 * math.cos(2.0 * th + 0.3 * y)) * taper
            ring.append(bm.verts.new(c + r * (math.cos(th) * right + math.sin(th) * up)))
        rings.append((c, ring))
    for i in range(n_rings - 1):
        _, r0 = rings[i]
        _, r1 = rings[i + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    fc, fr = rings[-1]
    cv = bm.verts.new(fc)
    for j in range(n_seg):
        bm.faces.new((fr[j], cv, fr[(j + 1) % n_seg]))
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    sf = bm.faces[len(bm.faces) // 2]
    if sf.normal.dot(vessel_center(sf.calc_center_median().y) - sf.calc_center_median()) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.normal_update()
    mesh = bpy.data.meshes.new("Vessel_Endothelium_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Vessel_Endothelium", mesh)
    obj.data.materials.append(mat_endo)
    link_to_collection(obj, coll)
    set_smooth(obj, subsurf_render=1, subsurf_view=1)
    return obj


def build_spiked_icosahedral_virus_mesh(name="Virus_Icosahedral_Mesh", core_r=0.115):
    bm = bmesh.new()
    ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=core_r)
    spike_dirs = [v.co.normalized().copy() for v in ret["verts"]]
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.008, segments=1, affect="EDGES", clamp_overlap=True)

    for d in spike_dirs:
        perp1 = d.orthogonal().normalized()
        perp2 = d.cross(perp1).normalized()
        n_s = 6
        r_stem = core_r * 0.14
        r_bulb = core_r * 0.28
        ring_base = [bm.verts.new(d * (core_r * 0.94) + r_stem * (math.cos(2 * math.pi * k / n_s) * perp1 + math.sin(2 * math.pi * k / n_s) * perp2)) for k in range(n_s)]
        ring_neck = [bm.verts.new(d * (core_r * 1.42) + r_stem * (math.cos(2 * math.pi * k / n_s) * perp1 + math.sin(2 * math.pi * k / n_s) * perp2)) for k in range(n_s)]
        ring_bulb = [bm.verts.new(d * (core_r * 1.56) + r_bulb * (math.cos(2 * math.pi * k / n_s) * perp1 + math.sin(2 * math.pi * k / n_s) * perp2)) for k in range(n_s)]
        tip_v = bm.verts.new(d * (core_r * 1.74))

        for k in range(n_s):
            kn = (k + 1) % n_s
            bm.faces.new((ring_base[k], ring_base[kn], ring_neck[kn], ring_neck[k]))
            bm.faces.new((ring_neck[k], ring_neck[kn], ring_bulb[kn], ring_bulb[k]))
            bm.faces.new((ring_bulb[k], ring_bulb[kn], tip_v))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_viral_antigen_diamond_mesh(name="AgViral_Diamond_Mesh"):
    bm = bmesh.new()
    w_ped = 0.028
    for x0, x1, z0, z1, hy in ((-w_ped, w_ped, -0.02, 0.08, 0.028),):
        vs = [
            bm.verts.new(Vector((x0, -hy, z0))), bm.verts.new(Vector((x1, -hy, z0))),
            bm.verts.new(Vector((x1, +hy, z0))), bm.verts.new(Vector((x0, +hy, z0))),
            bm.verts.new(Vector((x0, -hy, z1))), bm.verts.new(Vector((x1, -hy, z1))),
            bm.verts.new(Vector((x1, +hy, z1))), bm.verts.new(Vector((x0, +hy, z1))),
        ]
        bm.faces.new((vs[0], vs[3], vs[2], vs[1]))
        bm.faces.new((vs[4], vs[5], vs[6], vs[7]))
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((vs[k], vs[kn], vs[4 + kn], vs[4 + k]))

    bot = bm.verts.new(Vector((0.0, 0.0, 0.065)))
    top = bm.verts.new(Vector((0.0, 0.0, 0.235)))
    eq = [
        bm.verts.new(Vector((0.072, 0.0, 0.15))),
        bm.verts.new(Vector((0.0, 0.072, 0.15))),
        bm.verts.new(Vector((-0.072, 0.0, 0.15))),
        bm.verts.new(Vector((0.0, -0.072, 0.15))),
    ]
    for k in range(4):
        kn = (k + 1) % 4
        bm.faces.new((bot, eq[kn], eq[k]))
        bm.faces.new((eq[k], eq[kn], top))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_tcr_receptor_cup_mesh(name="TCR_Receptor_Cup_Mesh"):
    bm = bmesh.new()
    hy = 0.042
    quads = [
        [(-0.042, 0.0), (0.042, 0.0), (0.055, 0.14), (-0.055, 0.14)],
        [(-0.088, 0.14), (0.0, 0.14), (-0.074, 0.28), (-0.098, 0.28)],
        [(0.0, 0.14), (0.088, 0.14), (0.098, 0.28), (0.074, 0.28)],
    ]
    for q in quads:
        fr = [bm.verts.new(Vector((x, -hy, z))) for x, z in q]
        bk = [bm.verts.new(Vector((x, +hy, z))) for x, z in q]
        bm.faces.new((fr[0], fr[3], fr[2], fr[1]))
        bm.faces.new((bk[0], bk[1], bk[2], bk[3]))
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((fr[k], fr[kn], bk[kn], bk[k]))

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.006, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_perforin_pore_mesh(name="Perforin_Pore_Mesh", outer_r=0.056, inner_r=0.036, thickness=0.032):
    """
    Fine transmembrane poly-perforin collar (slot 0: copper-rose biological ring)
    plus a recessed dark circular core disc (slot 1: deep perforation lumen).
    Oriented with the pore channel along local +Z.
    """
    bm = bmesh.new()
    n_seg = 28
    n_prof = 12
    r_mid = 0.5 * (outer_r + inner_r)
    r_tube = 0.5 * (outer_r - inner_r)
    z_scale = (thickness * 0.5) / max(0.001, r_tube)

    ring_loops = []
    for i in range(n_seg):
        theta = (2.0 * math.pi * i) / n_seg
        ct, st = math.cos(theta), math.sin(theta)
        loop = []
        for j in range(n_prof):
            phi = (2.0 * math.pi * j) / n_prof
            # Subtle 12-subunit poly-perforin scalloping around perimeter
            subunit = 1.0 + 0.07 * math.cos(12.0 * theta)
            rr = r_mid + r_tube * subunit * math.cos(phi)
            zz = r_tube * z_scale * math.sin(phi)
            loop.append(bm.verts.new(Vector((rr * ct, rr * st, zz))))
        ring_loops.append(loop)

    for i in range(n_seg):
        inext = (i + 1) % n_seg
        l0, l1 = ring_loops[i], ring_loops[inext]
        for j in range(n_prof):
            jn = (j + 1) % n_prof
            f = bm.faces.new((l0[j], l1[j], l1[jn], l0[jn]))
            f.material_index = 0

    # Recessed dark perforation core disc at z = -0.004..-0.008 (clean lumen without icosphere clipping)
    hole_r = inner_r + 0.005
    center_v = bm.verts.new(Vector((0.0, 0.0, -0.008)))
    hole_verts = [
        bm.verts.new(Vector((hole_r * math.cos(2.0 * math.pi * i / n_seg),
                             hole_r * math.sin(2.0 * math.pi * i / n_seg),
                             -0.004)))
        for i in range(n_seg)
    ]
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        f_hole = bm.faces.new((center_v, hole_verts[i], hole_verts[inext]))
        f_hole.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_cytoplasm_droplet_mesh(name="Cytoplasm_Droplet_Mesh"):
    """Fine organic viscous cytoplasm micro-droplet elongated along local +Z."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.028)
    for v in bm.verts:
        p = v.co
        zn = p.z / 0.028  # -1..+1
        # Tapered trailing tail (-Z) and plump leading teardrop head (+Z)
        taper = 0.72 + 0.42 * (0.5 * (zn + 1.0))
        n_val = 1.0 + 0.14 * noise.noise(p * 32.0 + Vector((1.3, 2.7, 0.4)))
        v.co = Vector((p.x * taper * n_val, p.y * taper * n_val, p.z * 1.85 * n_val))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def eval_infected_cell_lysis(d, lysis_phase=0.0, deflate_phase=0.0):
    """
    Deforms the virus-infected host cell:
    - Basis (lysis=0, deflate=0): swollen infected cell
    - Lysis (lysis=1, deflate=0): synaptic perforin craters + 5 circular pore craters + apoptotic blebs
    - Deflate_Collapse (lysis=1, deflate=1): deeply collapsed, shrunken, wrinkled shell (r *= 0.48)
    """
    r = 0.94 + 0.06 * noise.noise(d * 2.5 + Vector((1.2, 0.4, 2.8)))

    # Flattened synaptic contact zone on left side (-X facing the LTc)
    syn_dir = Vector((-0.98, -0.12, 0.12)).normalized()
    syn_align = max(0.0, d.dot(syn_dir))
    r -= 0.10 * (syn_align ** 2.5)

    if syn_align > 0.35 and lysis_phase > 0.0:
        crater_noise = 1.0 - abs(noise.noise(d * 8.5 + Vector((3.1, 1.4, 0.7))))
        crater = (max(0.0, crater_noise) ** 2.8) * 0.22 * lysis_phase * ((syn_align - 0.35) / 0.65)
        r -= crater

    # Carve tight, clean circular pore craters at each of the 6 PORE_DIRS (sigma=0.070 matches subd=4 spacing)
    if lysis_phase > 0.0:
        for pdir in PORE_DIRS:
            dot_p = min(1.0, max(-1.0, d.dot(pdir)))
            theta_p = math.acos(dot_p)
            if theta_p < 0.16:
                indent = 0.13 * lysis_phase * math.exp(-(theta_p ** 2) / (2.0 * 0.070 ** 2))
                r -= indent

    # Dramatic apoptotic membrane blebs during lysis
    bleb_zone = max(0.0, d.dot(Vector((0.75, 0.0, 0.15)).normalized()) + 0.25)
    if lysis_phase > 0.0:
        b1 = max(0.0, noise.noise(d * 4.4 + Vector((0.5, 2.2, 1.9))))
        b2 = max(0.0, 1.0 - abs(noise.noise(d * 7.2 + Vector((2.1, 0.8, 3.4)))))
        bleb_swell = lysis_phase * (0.28 * (b1 ** 1.7) + 0.16 * (b2 ** 2.6)) * min(1.0, bleb_zone)
        collapse = 0.13 * lysis_phase * (1.0 - b1)
        r += bleb_swell - collapse

    # Sequence 2: Dramatic deflation & inward wrinkling as cytoplasm drains out!
    if deflate_phase > 0.0:
        wrinkle = 1.0 - abs(noise.noise(d * 5.8 + Vector((4.2, 1.1, 3.6))))
        # Deeply hollow out front-left & center while shrinking overall radius to ~48%
        r *= (1.0 - 0.50 * deflate_phase)
        r -= 0.16 * deflate_phase * (wrinkle ** 1.6)
        r = max(0.22, r)

    return d * r


def build_cellular_immunity_actors(coll_hero, mats):
    virus_mesh = build_spiked_icosahedral_virus_mesh()
    virus_mesh.materials.append(mats["virus"])

    ag_viral_mesh = build_viral_antigen_diamond_mesh()
    ag_viral_mesh.materials.append(mats["ag_viral"])

    tcr_mesh = build_tcr_receptor_cup_mesh()
    tcr_mesh.materials.append(mats["tcr"])

    pore_mesh = build_perforin_pore_mesh()
    pore_mesh.materials.append(mats["pore_ring"])
    pore_mesh.materials.append(mats["pore_hole"])

    cyto_mesh = build_cytoplasm_droplet_mesh()
    cyto_mesh.materials.append(mats["cytoplasm"])

    bm_perf = bmesh.new()
    bmesh.ops.create_icosphere(bm_perf, subdivisions=2, radius=0.048)
    bmesh.ops.recalc_face_normals(bm_perf, faces=bm_perf.faces)
    perf_mesh = bpy.data.meshes.new("Perforin_Mesh")
    bm_perf.to_mesh(perf_mesh)
    bm_perf.free()
    perf_mesh.materials.append(mats["perforin"])

    # --- 1. CYTOTOXIC T LYMPHOCYTE (LTc) ---
    bm_lt = bmesh.new()
    bmesh.ops.create_icosphere(bm_lt, subdivisions=5, radius=0.72)
    syn_right = Vector((0.98, 0.08, -0.06)).normalized()
    for v in bm_lt.verts:
        d = v.co.normalized()
        nv = 1.0 - abs(noise.noise(d * 17.5 + Vector((2.1, 0.8, 3.3))))
        villi = (max(0.0, nv) ** 3.6) * 0.082
        reach = 0.16 * (max(0.0, d.dot(syn_right)) ** 2.6)
        v.co = d * (0.70 + 0.025 * noise.noise(d * 3.5) + villi + reach)
    bmesh.ops.recalc_face_normals(bm_lt, faces=bm_lt.faces)
    lt_mesh = bpy.data.meshes.new("LTc_Cytotoxique_Mesh")
    bm_lt.to_mesh(lt_mesh)
    bm_lt.free()

    ltc = bpy.data.objects.new("LTc_Lymphocyte_T_Cytotoxique", lt_mesh)
    ltc.data.materials.append(mats["ltc"])
    link_to_collection(ltc, coll_hero)
    set_smooth(ltc)

    bm_ln = bmesh.new()
    bmesh.ops.create_icosphere(bm_ln, subdivisions=3, radius=0.45)
    bmesh.ops.recalc_face_normals(bm_ln, faces=bm_ln.faces)
    ln_mesh = bpy.data.meshes.new("LTc_Nucleus_Mesh")
    bm_ln.to_mesh(ln_mesh)
    bm_ln.free()
    lt_nuc = bpy.data.objects.new("LTc_Nucleus", ln_mesh)
    lt_nuc.parent = ltc
    lt_nuc.location = Vector((-0.12, 0.05, 0.02))
    lt_nuc.data.materials.append(mats["ltc_nuc"])
    link_to_collection(lt_nuc, coll_hero)
    set_smooth(lt_nuc)

    # Act 1: approach (1->22) & lock onto target (22->108); Act 2: detach & patrol away (108->160)
    ltc_start_pos = Vector((-1.30, 0.82, 0.00))
    ltc_contact_pos = Vector((-1.02, 0.84, -0.02))
    ltc_detach_pos = Vector((-1.35, 0.86, +0.12))
    for f, p, rz in (
        (FRAME_START, ltc_start_pos, 0.0),
        (22, ltc_contact_pos, 0.0),
        (HERO_FRAME, ltc_contact_pos, 0.0),
        (108, ltc_contact_pos, 0.0),
        (134, Vector((-1.18, 0.85, +0.05)), 0.08),
        (FRAME_END, ltc_detach_pos, 0.18),
    ):
        ltc.location = p
        ltc.rotation_euler = Euler((0.0, 0.0, rz), "XYZ")
        ltc.keyframe_insert(data_path="location", frame=f)
        ltc.keyframe_insert(data_path="rotation_euler", frame=f)

    # --- 2. VIRUS-INFECTED HOST CELL (2 Shape Keys + Collapse + Complete Disappearance) ---
    bm_inf = bmesh.new()
    bmesh.ops.create_icosphere(bm_inf, subdivisions=5, radius=1.0)
    bm_inf.verts.ensure_lookup_table()
    inf_dirs = [v.co.normalized().copy() for v in bm_inf.verts]
    for idx, v in enumerate(bm_inf.verts):
        v.co = eval_infected_cell_lysis(inf_dirs[idx], lysis_phase=0.0, deflate_phase=0.0)
    bmesh.ops.recalc_face_normals(bm_inf, faces=bm_inf.faces)
    inf_mesh = bpy.data.meshes.new("Infected_Cell_Mesh")
    bm_inf.to_mesh(inf_mesh)
    bm_inf.free()

    inf_pos = Vector((+0.80, 0.88, -0.06))
    inf_cell = bpy.data.objects.new("CelluleInfectee_01", inf_mesh)
    inf_cell.location = inf_pos
    inf_cell.data.materials.append(mats["infected"])
    link_to_collection(inf_cell, coll_hero)
    set_smooth(inf_cell)

    inf_cell.shape_key_add(name="Basis", from_mix=False)
    sk_lysis = inf_cell.shape_key_add(name="Lysis_Destruction", from_mix=False)
    sk_deflate = inf_cell.shape_key_add(name="Deflate_Collapse", from_mix=False)
    for idx, d in enumerate(inf_dirs):
        sk_lysis.data[idx].co = eval_infected_cell_lysis(d, lysis_phase=1.0, deflate_phase=0.0)
        # Deflate_Collapse adds the delta from Lysis state to full collapse!
        basis_co = eval_infected_cell_lysis(d, lysis_phase=0.0, deflate_phase=0.0)
        lysis_co = eval_infected_cell_lysis(d, lysis_phase=1.0, deflate_phase=0.0)
        full_collapse_co = eval_infected_cell_lysis(d, lysis_phase=1.0, deflate_phase=1.0)
        sk_deflate.data[idx].co = basis_co + (full_collapse_co - lysis_co)

    for f, val in ((1, 0.0), (24, 0.12), (HERO_FRAME, 0.72), (90, 1.0), (160, 1.0)):
        sk_lysis.value = val
        sk_lysis.keyframe_insert(data_path="value", frame=f)

    for f, val in ((1, 0.0), (62, 0.0), (104, 0.70), (134, 1.0), (160, 1.0)):
        sk_deflate.value = val
        sk_deflate.keyframe_insert(data_path="value", frame=f)

    # Scale shrink & total disappearance by frame 148
    for f, sc in ((1, 1.0), (96, 1.0), (118, 0.72), (134, 0.32), (144, 0.06), (148, 0.001), (160, 0.001)):
        inf_cell.scale = (sc, sc, sc)
        inf_cell.keyframe_insert(data_path="scale", frame=f)
    keyframe_hide_render(inf_cell, hide_frame=148)

    # Distressed host nucleus inside infected cell (dissolves & shrinks with cell)
    bm_in = bmesh.new()
    bmesh.ops.create_icosphere(bm_in, subdivisions=3, radius=0.40)
    for v in bm_in.verts:
        v.co *= (1.0 + 0.14 * noise.noise(v.co * 4.2))
    bmesh.ops.recalc_face_normals(bm_in, faces=bm_in.faces)
    in_mesh = bpy.data.meshes.new("Infected_Nucleus_Mesh")
    bm_in.to_mesh(in_mesh)
    bm_in.free()
    inf_nuc = bpy.data.objects.new("CelluleInfectee_Nucleus", in_mesh)
    inf_nuc.parent = inf_cell
    inf_nuc.location = Vector((0.18, 0.16, -0.10))
    inf_nuc.data.materials.append(mats["inf_nuc"])
    link_to_collection(inf_nuc, coll_hero)
    set_smooth(inf_nuc)
    keyframe_hide_render(inf_nuc, hide_frame=148)

    # --- 3. 6 SUBTLE CIRCULAR MEMBRANE PERFORATIONS (Pore_Perforine_01..06, parented to inf_cell) ---
    for p_i, pdir in enumerate(PORE_DIRS):
        pore = bpy.data.objects.new(f"Pore_Perforine_{p_i + 1:02d}", pore_mesh)
        pore.parent = inf_cell
        pore.rotation_euler = pdir.to_track_quat("Z", "Y").to_euler()
        link_to_collection(pore, coll_hero)
        set_smooth(pore)

        # Evaluate local crater surface depth so each subtle pore sits flush in the lipid bilayer
        r_surf_open = eval_infected_cell_lysis(pdir, lysis_phase=0.72, deflate_phase=0.0).length + 0.024
        r_surf_mid = eval_infected_cell_lysis(pdir, lysis_phase=1.0, deflate_phase=0.62).length + 0.020
        r_surf_def = eval_infected_cell_lysis(pdir, lysis_phase=1.0, deflate_phase=1.0).length + 0.014

        loc_open = pdir * r_surf_open
        loc_mid = pdir * r_surf_mid
        loc_def = pdir * r_surf_def
        ps = PORE_SCALES[p_i]
        for f, loc, sc in (
            (1, loc_open, 0.001),
            (28, loc_open, 0.001),
            (50, loc_open, 0.85 * ps),
            (HERO_FRAME, loc_open, 1.00 * ps),
            (78, loc_open, 1.04 * ps),
            (100, loc_mid, 0.82 * ps),
            (112, loc_mid * 0.90, 0.72 * ps),
            (134, loc_def, 0.42 * ps),
            (145, loc_def * 0.65, 0.001),
            (160, loc_def * 0.65, 0.001),
        ):
            pore.location = loc
            pore.scale = (sc, sc, sc)
            pore.keyframe_insert(data_path="location", frame=f)
            pore.keyframe_insert(data_path="scale", frame=f)
        keyframe_hide_render(pore, hide_frame=148)

    # --- 4. FINE CYTOPLASM DRAINAGE JETS (Cytoplasme_Fuite_01..42) ---
    rng = random.Random(RANDOM_SEED + 19)
    jet_counter = 0
    for p_i, pdir in enumerate(PORE_DIRS):
        # 7 fine droplets per pore: wave 0 visible at HERO_FRAME=62, waves 1..6 during frames 53..120
        r_pore_open = eval_infected_cell_lysis(pdir, lysis_phase=0.72, deflate_phase=0.0).length + 0.005
        r_pore_mid = eval_infected_cell_lysis(pdir, lysis_phase=1.0, deflate_phase=0.62).length
        for w_i in range(7):
            jet_counter += 1
            drop = bpy.data.objects.new(f"Cytoplasme_Fuite_{jet_counter:02d}", cyto_mesh)
            link_to_collection(drop, coll_hero)
            set_smooth(drop)

            f_start = 44 + w_i * 9 + (p_i % 3) * 2
            f_emerge = f_start + 12
            f_drift = f_start + 34
            f_gone = min(152, f_start + 52)

            jitter = Vector((rng.uniform(-0.14, 0.14), rng.uniform(-0.10, 0.06), rng.uniform(-0.20, 0.05)))
            out_vec = (pdir + Vector((0.06, -0.14, -0.34)) + jitter).normalized()
            drop.rotation_euler = out_vec.to_track_quat("Z", "Y").to_euler()

            # Pore radial position tracks cell surface shrinkage as cytoplasm drains
            defl_frac = max(0.0, min(1.0, (f_start - 62) / 56.0))
            r_pore = r_pore_open * (1.0 - defl_frac) + r_pore_mid * defl_frac
            p_origin = inf_pos + pdir * (r_pore - 0.015)
            p_out1 = p_origin + out_vec * rng.uniform(0.22, 0.36)
            p_out2 = p_origin + out_vec * rng.uniform(0.55, 0.85) + Vector((0.0, 0.0, -0.22))
            sc_peak = rng.uniform(0.65, 1.25)

            drop.location = p_origin
            drop.scale = (0.001, 0.001, 0.001)
            drop.keyframe_insert(data_path="location", frame=1)
            drop.keyframe_insert(data_path="scale", frame=1)

            drop.location = p_origin
            drop.scale = (0.001, 0.001, 0.001)
            drop.keyframe_insert(data_path="location", frame=f_start)
            drop.keyframe_insert(data_path="scale", frame=f_start)

            drop.location = p_out1
            drop.scale = (sc_peak, sc_peak, sc_peak * 1.15)
            drop.keyframe_insert(data_path="location", frame=f_emerge)
            drop.keyframe_insert(data_path="scale", frame=f_emerge)

            drop.location = p_out2
            drop.scale = (sc_peak * 0.72, sc_peak * 0.72, sc_peak * 0.72)
            drop.keyframe_insert(data_path="location", frame=f_drift)
            drop.keyframe_insert(data_path="scale", frame=f_drift)

            drop.location = p_out2 + Vector((0.05, 0.0, -0.18))
            drop.scale = (0.001, 0.001, 0.001)
            drop.keyframe_insert(data_path="location", frame=f_gone)
            drop.keyframe_insert(data_path="scale", frame=f_gone)
            keyframe_hide_render(drop, hide_frame=152)

    # --- 5. VIRIONS (Intracellular + Bursting + Free) ---
    intra_virus_offsets = [
        (Vector((-0.28, -0.22, +0.34)), False),
        (Vector((+0.12, -0.32, +0.42)), False),
        (Vector((-0.18, -0.28, -0.38)), False),
        (Vector((+0.34, -0.24, -0.32)), False),
        (Vector((+0.46, -0.18, +0.18)), True),
        (Vector((+0.55, -0.12, -0.14)), True),
        (Vector((+0.38, -0.15, +0.48)), True),
    ]
    for v_idx, (v_off, bursts_out) in enumerate(intra_virus_offsets):
        vir = bpy.data.objects.new(f"Virus_Intracellulaire_{v_idx + 1:02d}", virus_mesh)
        link_to_collection(vir, coll_hero)
        set_smooth(vir)
        p_base = inf_pos + v_off
        if bursts_out:
            out_dir = v_off.normalized()
            for f, mult, sc in (
                (1, 0.0, 0.92),
                (36, 0.05, 0.92),
                (HERO_FRAME, 0.58, 0.92),
                (108, 1.15, 0.85),
                (134, 1.55, 0.35),
                (148, 1.80, 0.001),
            ):
                vir.location = p_base + out_dir * (0.72 * mult)
                vir.rotation_euler = Euler((0.6 * mult, 0.9 * mult, 0.4 * mult), "XYZ")
                vir.scale = (sc, sc, sc)
                vir.keyframe_insert(data_path="location", frame=f)
                vir.keyframe_insert(data_path="rotation_euler", frame=f)
                vir.keyframe_insert(data_path="scale", frame=f)
            keyframe_hide_render(vir, hide_frame=148)
        else:
            vir.parent = inf_cell
            vir.location = v_off
            vir.scale = (0.92, 0.92, 0.92)
            vir.rotation_euler = Euler((v_idx * 0.7, v_idx * 0.5, 0.3), "XYZ")
            keyframe_hide_render(vir, hide_frame=148)

    free_virus_specs = [
        (Vector((+2.05, 0.78, +0.58)), Vector((+0.18, 0.0, +0.20)), 1.25),
        (Vector((+2.18, 0.92, -0.05)), Vector((+0.22, 0.0, -0.10)), 1.15),
        (Vector((+1.92, 0.85, -0.72)), Vector((+0.16, 0.0, -0.18)), 1.20),
    ]
    for fv_i, (p_h, drift, sc) in enumerate(free_virus_specs):
        fvir = bpy.data.objects.new(f"Virus_Libre_{fv_i + 1:02d}", virus_mesh)
        link_to_collection(fvir, coll_hero)
        set_smooth(fvir)
        for f, pos, dr, s_val in (
            (1, p_h - drift * 0.6, -0.4, sc),
            (HERO_FRAME, p_h, 0.0, sc),
            (114, p_h + drift * 0.7, +0.5, sc * 0.85),
            (148, p_h + drift * 1.4, +0.9, 0.001),
        ):
            fvir.location = pos
            fvir.rotation_euler = Euler((0.4 + dr, 0.7 - dr, 0.2), "XYZ")
            fvir.scale = (s_val, s_val, s_val)
            fvir.keyframe_insert(data_path="location", frame=f)
            fvir.keyframe_insert(data_path="rotation_euler", frame=f)
            fvir.keyframe_insert(data_path="scale", frame=f)
        keyframe_hide_render(fvir, hide_frame=148)

    # --- 6. IMMUNOLOGICAL SYNAPSE: TCR Receptors interlocking with Surface Viral Antigens ---
    synapse_z_offsets = [+0.28, -0.26]
    ag_idx = 0
    for s_i, dz in enumerate(synapse_z_offsets):
        ag_idx += 1
        ag_syn = bpy.data.objects.new(f"AgViral_Synapse_{ag_idx:02d}", ag_viral_mesh)
        ag_syn.location = Vector((-0.02, 0.82, -0.04 + dz))
        ag_syn.rotation_euler = Euler((0.0, math.radians(-90.0), 0.0), "XYZ")
        link_to_collection(ag_syn, coll_hero)
        set_smooth(ag_syn)
        for f, sc in ((1, 1.15), (108, 1.15), (132, 0.45), (146, 0.001)):
            ag_syn.scale = (sc, sc, sc)
            ag_syn.keyframe_insert(data_path="scale", frame=f)
        keyframe_hide_render(ag_syn, hide_frame=148)

        tcr = bpy.data.objects.new(f"LTc_RecepteurT_{s_i + 1:02d}", tcr_mesh)
        tcr.parent = ltc
        tcr.scale = (1.10, 1.10, 1.10)
        tcr.location = Vector((+0.73, -0.02, -0.02 + dz))
        tcr.rotation_euler = Euler((0.0, math.radians(+90.0), 0.0), "XYZ")
        link_to_collection(tcr, coll_hero)
        set_smooth(tcr)

    extra_ag_angles = [math.radians(38), math.radians(72), math.radians(115), math.radians(-68), math.radians(-118)]
    for ang_a in extra_ag_angles:
        ag_idx += 1
        dir_xz = Vector((math.cos(ang_a), 0.0, math.sin(ang_a)))
        ag_s = bpy.data.objects.new(f"AgViral_Surface_{ag_idx:02d}", ag_viral_mesh)
        ag_s.parent = inf_cell
        ag_s.scale = (1.10, 1.10, 1.10)
        ag_s.location = dir_xz * 0.80 + Vector((0.0, -0.06, 0.0))
        phi = math.atan2(dir_xz.x, dir_xz.z)
        ag_s.rotation_euler = Euler((0.0, phi, 0.0), "XYZ")
        link_to_collection(ag_s, coll_hero)
        set_smooth(ag_s)
        keyframe_hide_render(ag_s, hide_frame=148)

    # --- 7. CYTOLYTIC PERFORIN / GRANZYME GRANULES firing across the synapse ---
    for p_i in range(16):
        perf = bpy.data.objects.new(f"Perforine_Granule_{p_i + 1:02d}", perf_mesh)
        sc = rng.uniform(0.85, 1.30)
        link_to_collection(perf, coll_hero)
        set_smooth(perf)

        z_lane = rng.uniform(-0.24, +0.24)
        y_lane = 0.78 + rng.uniform(-0.16, +0.08)
        p_inside_ltc = Vector((-0.65 + rng.uniform(-0.18, 0.12), y_lane, z_lane))
        p_synapse = Vector((-0.24 + (p_i / 15.0) * 0.44, y_lane, z_lane))
        p_penetrate = p_synapse + Vector((0.24, -0.04, rng.uniform(-0.05, 0.05)))

        for f, pos, s_val in (
            (1, p_inside_ltc - Vector((0.22, 0, 0)), sc),
            (22, p_inside_ltc, sc),
            (HERO_FRAME, p_synapse, sc),
            (92, p_penetrate, sc * 0.90),
            (140, p_penetrate + Vector((0.15, 0.0, 0.0)), 0.001),
        ):
            perf.location = pos
            perf.scale = (s_val, s_val, s_val)
            perf.keyframe_insert(data_path="location", frame=f)
            perf.keyframe_insert(data_path="scale", frame=f)
        keyframe_hide_render(perf, hide_frame=142)

    # --- 8. APOPTOTIC MEMBRANE DEBRIS detaching and dissolving ---
    bm_deb = bmesh.new()
    bmesh.ops.create_icosphere(bm_deb, subdivisions=2, radius=0.095)
    for v in bm_deb.verts:
        v.co *= (1.0 + 0.25 * noise.noise(v.co * 6.0))
    bmesh.ops.recalc_face_normals(bm_deb, faces=bm_deb.faces)
    deb_mesh = bpy.data.meshes.new("Apoptotic_Bleb_Debris_Mesh")
    bm_deb.to_mesh(deb_mesh)
    bm_deb.free()
    deb_mesh.materials.append(mats["infected"])

    debris_dirs = [
        Vector((0.88, -0.10, 0.46)),
        Vector((0.96, -0.08, 0.10)),
        Vector((0.90, -0.12, -0.35)),
        Vector((0.68, -0.06, 0.72)),
        Vector((0.70, -0.08, -0.68)),
    ]
    for d_i, dd in enumerate(debris_dirs):
        dn = dd.normalized()
        deb = bpy.data.objects.new(f"CelluleInfectee_Debris_{d_i + 1:02d}", deb_mesh)
        sc = rng.uniform(0.75, 1.25)
        link_to_collection(deb, coll_hero)
        set_smooth(deb)
        for f, dist, s_f in (
            (1, 0.65, 0.02),
            (36, 0.82, 0.35),
            (HERO_FRAME, 1.05, sc),
            (108, 1.50, sc * 0.85),
            (132, 1.82, sc * 0.35),
            (148, 2.05, 0.001),
        ):
            deb.location = inf_pos + dn * dist
            deb.scale = (s_f, s_f, s_f)
            deb.keyframe_insert(data_path="location", frame=f)
            deb.keyframe_insert(data_path="scale", frame=f)
        keyframe_hide_render(deb, hide_frame=148)

    # --- 9. HEALTHY UNINFECTED CELL spared in upper-left ---
    bm_hc = bmesh.new()
    bmesh.ops.create_icosphere(bm_hc, subdivisions=4, radius=0.49)
    for v in bm_hc.verts:
        d = v.co.normalized()
        v.co = d * (0.49 + 0.032 * noise.noise(d * 3.8) + 0.014 * (1.0 - abs(noise.noise(d * 8.5))))
    bmesh.ops.recalc_face_normals(bm_hc, faces=bm_hc.faces)
    hc_mesh = bpy.data.meshes.new("Healthy_Cell_Mesh")
    bm_hc.to_mesh(hc_mesh)
    bm_hc.free()

    healthy = bpy.data.objects.new("CelluleSaine_Epargnee", hc_mesh)
    healthy.data.materials.append(mats["healthy"])
    link_to_collection(healthy, coll_hero)
    set_smooth(healthy, subsurf_render=1, subsurf_view=1)

    bm_hn = bmesh.new()
    bmesh.ops.create_icosphere(bm_hn, subdivisions=3, radius=0.23)
    bmesh.ops.recalc_face_normals(bm_hn, faces=bm_hn.faces)
    hn_mesh = bpy.data.meshes.new("Healthy_Nucleus_Mesh")
    bm_hn.to_mesh(hn_mesh)
    bm_hn.free()
    hn_obj = bpy.data.objects.new("CelluleSaine_Nucleus", hn_mesh)
    hn_obj.parent = healthy
    hn_obj.data.materials.append(mats["healthy_nuc"])
    link_to_collection(hn_obj, coll_hero)
    set_smooth(hn_obj)

    p_hc0 = Vector((-2.10, 1.30, +0.86))
    p_hc1 = Vector((-2.04, 1.36, +0.88))
    for f, p in ((FRAME_START, p_hc0), (FRAME_END, p_hc1)):
        healthy.location = p
        healthy.keyframe_insert(data_path="location", frame=f)


def build_background_rbcs(coll_rbc, mat_rbc):
    C0, C1, C2 = 0.207, 2.002, -1.122
    n_u, n_v = 20, 36
    radius = 0.46
    bm = bmesh.new()
    tp, bp = None, None
    rings = []
    for iu in range(n_u + 1):
        u = (math.pi * iu) / n_u
        rn = math.sin(u)
        zn = 0.5 * math.cos(u) * (C0 + C1 * (rn ** 2) + C2 * (rn ** 4))
        if iu == 0:
            tp = bm.verts.new(Vector((0, 0, radius * zn)))
        elif iu == n_u:
            bp = bm.verts.new(Vector((0, 0, radius * zn)))
        else:
            rings.append([bm.verts.new(Vector((radius * rn * math.cos(2 * math.pi * iv / n_v),
                                               radius * rn * math.sin(2 * math.pi * iv / n_v),
                                               radius * zn))) for iv in range(n_v)])
    for iv in range(n_v):
        bm.faces.new((tp, rings[0][iv], rings[0][(iv + 1) % n_v]))
        bm.faces.new((rings[-1][iv], bp, rings[-1][(iv + 1) % n_v]))
    for ir in range(len(rings) - 1):
        for iv in range(n_v):
            ivn = (iv + 1) % n_v
            bm.faces.new((rings[ir][iv], rings[ir + 1][iv], rings[ir + 1][ivn], rings[ir][ivn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    rbc_mesh = bpy.data.meshes.new("RBC_Mesh")
    bm.to_mesh(rbc_mesh)
    bm.free()
    rbc_mesh.materials.append(mat_rbc)

    rng = random.Random(RANDOM_SEED + 77)
    placed = []
    count = 0
    for _ in range(250):
        if count >= 24:
            break
        ym = rng.uniform(3.2, 15.5)
        rf = math.sqrt(rng.uniform(0.05, 0.75))
        th = rng.uniform(0, 6.28)
        c, right, up, _ = vessel_frame(ym)
        pt = c + (VESSEL_RADIUS - 0.65) * rf * (math.cos(th) * right + math.sin(th) * up)
        if any((pt - p).length < 0.88 for p in placed):
            continue
        placed.append(pt)
        rbc = bpy.data.objects.new(f"RBC_{count:02d}", rbc_mesh)
        link_to_collection(rbc, coll_rbc)
        set_smooth(rbc)
        rot0 = Vector((rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)))
        for frac, f in ((0.0, FRAME_START), (1.0, FRAME_END)):
            yk = ym + (frac - 0.5) * 4.8
            ck, rk, uk, _ = vessel_frame(yk)
            rbc.location = ck + (VESSEL_RADIUS - 0.65) * rf * (math.cos(th) * rk + math.sin(th) * uk)
            rbc.rotation_euler = Euler((rot0.x + 0.9 * frac, rot0.y - 0.75 * frac, rot0.z), "XYZ")
            rbc.keyframe_insert(data_path="location", frame=f)
            rbc.keyframe_insert(data_path="rotation_euler", frame=f)
        count += 1


def add_area_light(name, coll, loc, target, energy, color, size=1.5, spread_deg=80.0):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "DISK"
    ld.size = size
    if hasattr(ld, "spread"):
        ld.spread = math.radians(spread_deg)
    obj = bpy.data.objects.new(name, ld)
    obj.location = loc
    obj.rotation_euler = (target - loc).normalized().to_track_quat("-Z", "Y").to_euler()
    link_to_collection(obj, coll)
    return obj


def setup_stage(coll_lights, coll_cam):
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World_Scene3")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.020, 0.002, 0.004, 1.0)
        bg.inputs["Strength"].default_value = 0.42

    add_area_light("Light_Key_Synapse", coll_lights, Vector((-0.8, -2.5, 1.55)), Vector((0.0, 0.85, 0.0)), 38.0, (1.0, 0.97, 0.93), size=1.4, spread_deg=74.0)
    add_area_light("Light_Fill_Lysis", coll_lights, Vector((1.95, -2.0, 0.80)), Vector((0.95, 0.88, 0.0)), 22.0, (0.94, 0.96, 1.0), size=1.3, spread_deg=78.0)
    add_area_light("Light_Rim_Cyan", coll_lights, Vector((0.0, 3.8, 1.80)), Vector((0.0, 0.85, 0.0)), 50.0, (0.72, 0.92, 1.0), size=1.8, spread_deg=88.0)
    add_area_light("Light_Tunnel_Ruby1", coll_lights, vessel_center(7.2), Vector((0.0, 1.2, 0.0)), 90.0, (1.0, 0.12, 0.08), size=2.4, spread_deg=118.0)
    add_area_light("Light_Tunnel_Ruby2", coll_lights, vessel_center(14.8), vessel_center(7.2), 125.0, (1.0, 0.09, 0.05), size=2.8, spread_deg=135.0)

    focus_empty = bpy.data.objects.new("Focus_Synapse", None)
    focus_empty.location = Vector((0.0, 0.85, -0.02))
    link_to_collection(focus_empty, coll_cam)

    cam_data = bpy.data.cameras.new("Cam_Scene3_Cellular")
    cam_data.lens = 40.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus_empty
    cam_data.dof.aperture_fstop = 2.6
    cam_data.dof.aperture_blades = 7

    cam = bpy.data.objects.new("Cam_Scene3_Cellular", cam_data)
    link_to_collection(cam, coll_cam)
    scene.camera = cam

    p_cam0 = Vector((0.02, -5.35, 0.08))
    p_cam1 = Vector((0.00, -4.98, 0.05))
    p_cam2 = Vector((-0.02, -4.92, 0.05))
    aim = Vector((0.05, 0.88, -0.02))
    for f, pc in ((FRAME_START, p_cam0), (96, p_cam1), (FRAME_END, p_cam2)):
        cam.location = pc
        cam.rotation_euler = (aim - pc).normalized().to_track_quat("-Z", "Y").to_euler()
        cam.keyframe_insert(data_path="location", frame=f)
        cam.keyframe_insert(data_path="rotation_euler", frame=f)

    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END
    scene.render.fps = FPS
    scene.frame_set(HERO_FRAME)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
    if hasattr(scene.cycles, "denoising_prefilter"):
        try:
            scene.cycles.denoising_prefilter = "FAST"
        except Exception:
            pass
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_direct = 8.0
    scene.cycles.sample_clamp_indirect = 3.0
    scene.render.use_motion_blur = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.20

    vl = bpy.context.view_layer
    vl.use_pass_mist = True
    scene.world.mist_settings.start = 4.6
    scene.world.mist_settings.depth = 15.5
    scene.world.mist_settings.falloff = "QUADRATIC"

    scene.use_nodes = True
    cnt = scene.node_tree
    cnt.nodes.clear()
    rl = cnt.nodes.new("CompositorNodeRLayers")
    mm = cnt.nodes.new("CompositorNodeMath")
    mm.operation = "MULTIPLY"
    mm.inputs[1].default_value = 0.78
    cnt.links.new(rl.outputs["Mist"], mm.inputs[0])

    mix_m = cnt.nodes.new("CompositorNodeMixRGB")
    mix_m.use_clamp = False
    mix_m.inputs[2].default_value = (0.042, 0.003, 0.006, 1.0)
    cnt.links.new(mm.outputs["Value"], mix_m.inputs[0])
    cnt.links.new(rl.outputs["Image"], mix_m.inputs[1])

    glare = cnt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    glare.threshold = 1.15
    glare.mix = -0.78
    glare.size = 6
    cnt.links.new(mix_m.outputs["Image"], glare.inputs["Image"])

    comp = cnt.nodes.new("CompositorNodeComposite")
    cnt.links.new(glare.outputs["Image"], comp.inputs["Image"])


def main():
    reset_scene()
    c_set = ensure_collection("01_Vessel")
    c_hero = ensure_collection("02_Cellular_Cytotoxicity")
    c_rbc = ensure_collection("03_RBC_Background")
    c_lgt = ensure_collection("04_Lights")
    c_cam = ensure_collection("05_Camera")

    mats = {
        "endo": create_tissue_wall_material(),
        "rbc": create_rbc_material(),
        "ltc": create_ltc_material(),
        "ltc_nuc": create_nucleus_material("Mat_LTc_Nucleus", (0.06, 0.16, 0.36), 0.25, fade=False),
        "infected": create_infected_cell_material(),
        "inf_nuc": create_nucleus_material("Mat_Infected_Nucleus", (0.20, 0.06, 0.22), 0.20, fade=True),
        "healthy": create_healthy_cell_material(),
        "healthy_nuc": create_nucleus_material("Mat_Healthy_Nucleus", (0.35, 0.12, 0.16), 0.18, fade=False),
        "virus": create_virus_material(),
        "ag_viral": create_viral_antigen_material(),
        "tcr": create_tcr_receptor_material(),
        "perforin": create_perforin_material(),
        "pore_ring": create_pore_ring_material(),
        "pore_hole": create_pore_hole_material(),
        "cytoplasm": create_cytoplasm_leak_material(),
    }

    build_vessel_tunnel(c_set, mats["endo"])
    setup_stage(c_lgt, c_cam)
    build_cellular_immunity_actors(c_hero, mats)
    build_background_rbcs(c_rbc, mats["rbc"])

    for action in bpy.data.actions:
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    bpy.context.scene.frame_set(HERO_FRAME)
    bpy.context.view_layer.update()
    print(f"SCENE3_2SEQ_READY: objects={len(bpy.data.objects)}, frame={HERO_FRAME}, end={FRAME_END}")


main()
