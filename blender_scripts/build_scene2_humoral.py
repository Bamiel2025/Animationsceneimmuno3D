import bpy
import bmesh
import math
import random
from mathutils import Vector, Euler, Matrix, noise

# ==============================================================================
# SCENE 2: HUMORAL IMMUNITY & ANTIGEN-ANTIBODY SPECIFICITY (Blender 4.4)
# - Lymphocyte B secreting Y-shaped Anti-Diphtheria Antibodies (hollow triangle sites)
# - Diphtheria Bacteria with congruent small triangular antigens -> AGGLUTINATION
# - Tetanus Bacteria (drumstick shape) with spherical antigens -> NON-AGGLUTINATED
# ==============================================================================

RANDOM_SEED = 202
FRAME_START = 1
FRAME_END = 96
FPS = 24
HERO_FRAME = 64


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


def make_mix_rgba(nt, blend_type="MIX", factor=0.5, loc=(0, 0)):
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = blend_type
    mix.location = loc
    mix.inputs[0].default_value = factor
    rgba_in = [s for s in mix.inputs if s.type == "RGBA"]
    rgba_out = [s for s in mix.outputs if s.type == "RGBA"][0]
    return mix, mix.inputs[0], rgba_in[0], rgba_in[1], rgba_out


# ==============================================================================
# VESSEL GEOMETRY & COORDINATES
# ==============================================================================

VESSEL_RADIUS = 3.28


def vessel_center(y):
    u = max(0.0, y - 2.0)
    return Vector((0.045 * (u ** 1.52), y, 0.022 * (u ** 1.48)))


def vessel_frame(y):
    eps = 0.05
    t = (vessel_center(y + eps) - vessel_center(y - eps)).normalized()
    right = t.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(t).normalized()
    return vessel_center(y), right, up, t


# ==============================================================================
# MATERIALS
# ==============================================================================

def create_endothelium_material():
    mat = bpy.data.materials.new("Mat_Endothelium")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.5, 0.48, 1.5)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "SMOOTH_F1"
    if "Smoothness" in vor.inputs:
        vor.inputs["Smoothness"].default_value = 0.65
    vor.inputs["Scale"].default_value = 3.6
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.elements[0].color = (0.18, 0.012, 0.016, 1.0)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.028, 0.002, 0.004, 1.0)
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

    set_input(bsdf, ["Roughness"], 0.24)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.30)
    set_input(bsdf, ["Subsurface Radius"], (1.0, 0.15, 0.10))
    set_input(bsdf, ["Subsurface Scale"], 0.14)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.65)
    set_input(bsdf, ["Coat Roughness"], 0.08)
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
    set_input(bsdf, ["Coat Weight", "Coat"], 0.25)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_lymphocyte_b_material():
    mat = bpy.data.materials.new("Mat_Lymphocyte_B")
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
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = (0.14, 0.46, 0.78, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.55)
    e_mid.color = (0.38, 0.72, 0.94, 1.0)
    ramp.color_ramp.elements[-1].position = 0.88
    ramp.color_ramp.elements[-1].color = (0.88, 0.96, 1.0, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 30.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.20
    bump.inputs["Distance"].default_value = 0.025
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_input(bsdf, ["Roughness"], 0.30)
    set_input(bsdf, ["Transmission Weight", "Transmission"], 0.30)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.50)
    set_input(bsdf, ["Subsurface Radius"], (0.35, 0.70, 1.0))
    set_input(bsdf, ["Subsurface Scale"], 0.16)
    set_input(bsdf, ["Sheen Weight", "Sheen"], 0.85)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.42)
    set_input(bsdf, ["Coat Roughness"], 0.11)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_antibody_material():
    """Luminous warm gold-ivory glycoprotein shader so Y shape & hollow triangular notch pop crisply."""
    mat = bpy.data.materials.new("Mat_Antibody_Gold")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.38
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.elements[0].color = (0.86, 0.64, 0.16, 1.0)
    ramp.color_ramp.elements[1].position = 0.88
    ramp.color_ramp.elements[1].color = (1.0, 0.92, 0.62, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    set_input(bsdf, ["Metallic"], 0.12)
    set_input(bsdf, ["Roughness"], 0.18)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.35)
    set_input(bsdf, ["Subsurface Radius"], (1.0, 0.78, 0.28))
    set_input(bsdf, ["Subsurface Scale"], 0.06)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.55)
    set_input(bsdf, ["Coat Roughness"], 0.08)
    set_input(bsdf, ["Emission Color"], (0.98, 0.76, 0.22, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.16)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_antibody_notch_material():
    """Slightly darker bronze-gold inside the hollow triangular binding pocket so the triangle notch reads clearly!"""
    mat = bpy.data.materials.new("Mat_Antibody_Notch_Pocket")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (0.34, 0.18, 0.03, 1.0))
    set_input(bsdf, ["Roughness"], 0.38)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_diphtheria_bacteria_material():
    mat = bpy.data.materials.new("Mat_Bacillus_Diphtheria")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 26.0
    ns.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (0.07, 0.36, 0.22, 1.0)
    ramp.color_ramp.elements[1].position = 0.8
    ramp.color_ramp.elements[1].color = (0.22, 0.66, 0.40, 1.0)
    nt.links.new(ns.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.20
    bump.inputs["Distance"].default_value = 0.025
    nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_input(bsdf, ["Roughness"], 0.22)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.50)
    set_input(bsdf, ["Subsurface Radius"], (0.2, 0.8, 0.45))
    set_input(bsdf, ["Subsurface Scale"], 0.09)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.55)
    set_input(bsdf, ["Coat Roughness"], 0.09)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_diphtheria_antigen_material():
    """Vivid coral-orange small triangular antigens on diphtheria bacteria."""
    mat = bpy.data.materials.new("Mat_Antigen_Diphtheria_Triangle")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)
    set_input(bsdf, ["Base Color"], (0.98, 0.28, 0.06, 1.0))
    set_input(bsdf, ["Roughness"], 0.20)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.35)
    set_input(bsdf, ["Subsurface Radius"], (1.0, 0.35, 0.08))
    set_input(bsdf, ["Subsurface Scale"], 0.05)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.50)
    set_input(bsdf, ["Emission Color"], (1.0, 0.32, 0.06, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.20)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_tetanus_bacteria_material():
    """Distinct plum-bronze Clostridium tetani drumstick rods."""
    mat = bpy.data.materials.new("Mat_Bacillus_Tetanus")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_fast_sss(bsdf)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 28.0
    ns.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (0.30, 0.14, 0.42, 1.0)
    ramp.color_ramp.elements[1].position = 0.8
    ramp.color_ramp.elements[1].color = (0.58, 0.32, 0.72, 1.0)
    nt.links.new(ns.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_input(bsdf, ["Roughness"], 0.24)
    set_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.45)
    set_input(bsdf, ["Subsurface Radius"], (0.65, 0.35, 0.85))
    set_input(bsdf, ["Subsurface Scale"], 0.08)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.50)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_tetanus_antigen_material():
    """Spherical cyan-magenta antigens on tetanus bacteria (non-complementary to hollow triangles!)."""
    mat = bpy.data.materials.new("Mat_Antigen_Tetanus_Sphere")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (0.92, 0.18, 0.68, 1.0))
    set_input(bsdf, ["Roughness"], 0.18)
    set_input(bsdf, ["Coat Weight", "Coat"], 0.55)
    set_input(bsdf, ["Emission Color"], (0.95, 0.20, 0.70, 1.0))
    set_input(bsdf, ["Emission Strength"], 0.18)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_organelle_material(name, base_col, emit_strength=0.35):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Base Color"], (*base_col, 1.0))
    set_input(bsdf, ["Roughness"], 0.35)
    set_input(bsdf, ["Emission Color"], (*base_col, 1.0))
    set_input(bsdf, ["Emission Strength"], emit_strength)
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


# Exact Antibody Geometry Constants (shared with antigen docking solver!)
AB_ARM_ANGLE_RAD = math.radians(40.0)
AB_ARM_LEN = 0.40
AB_NOTCH_APEX_V = 0.23
AB_NOTCH_OPEN_HALF_U = 0.068
AB_ARM_HALF_W = 0.094


def add_extruded_quad_prism(bm, pts_2d_xz, half_y=0.050, mat_index=0, inner_edge_indices=()):
    """
    Extrudes a convex 2D quad [(x0,z0), (x1,z1), (x2,z2), (x3,z3)] (CCW in X-Z)
    along Y in [-half_y, +half_y]. Optionally assigns mat_index_inner=1 to specified side edges.
    """
    front = [bm.verts.new(Vector((x, -half_y, z))) for (x, z) in pts_2d_xz]
    back = [bm.verts.new(Vector((x, +half_y, z))) for (x, z) in pts_2d_xz]

    f_front = bm.faces.new((front[0], front[3], front[2], front[1]))
    f_back = bm.faces.new((back[0], back[1], back[2], back[3]))
    f_front.material_index = mat_index
    f_back.material_index = mat_index

    for k in range(4):
        kn = (k + 1) % 4
        fs = bm.faces.new((front[k], front[kn], back[kn], back[k]))
        fs.material_index = 1 if k in inner_edge_indices else mat_index


def build_antibody_y_mesh(name="Antibody_Y_HollowTriangle_Mesh"):
    """
    Builds a crisp 3D Y-shaped Anti-Diphtheria Antibody with unmistakable
    EQUILATERAL HOLLOW TRIANGLE binding sites (triangles creux) at both Fab tips!
    Slot 0: luminous gold antibody body
    Slot 1: darker bronze inner pocket walls inside the hollow triangle
    """
    bm = bmesh.new()
    hy = 0.048

    # 1. Central Crotch + Fc Stem (z from -0.35 up to +0.04) — slightly thinner Y to prevent coplanar Z-fighting at crotch!
    w_s = 0.056
    add_extruded_quad_prism(bm, [(-w_s, -0.35), (w_s, -0.35), (w_s, 0.04), (-w_s, 0.04)], half_y=hy - 0.003)

    # 2. Left & Right Fab Arms with sharp HOLLOW TRIANGLE notch at tips!
    for arm_idx, side in enumerate((-1.0, 1.0)):
        hy_arm = hy - 0.0015 * arm_idx
        ang = side * AB_ARM_ANGLE_RAD
        # Transform arm-local (u, v) -> (x, z) preserving CCW orientation!
        # v along arm, u to the right of arm
        sin_a, cos_a = math.sin(ang), math.cos(ang)

        def to_xz(u, v):
            return (u * cos_a + v * sin_a, -u * sin_a + v * cos_a)

        W = AB_ARM_HALF_W
        v0 = -0.02
        v_apex = AB_NOTCH_APEX_V
        v_tip = AB_ARM_LEN
        U_open = AB_NOTCH_OPEN_HALF_U

        # Lower arm shaft: [-W..0] and [0..+W] from v0 to v_apex
        add_extruded_quad_prism(bm, [
            to_xz(-W, v0), to_xz(0.0, v0), to_xz(0.0, v_apex), to_xz(-W, v_apex)
        ], half_y=hy_arm)
        add_extruded_quad_prism(bm, [
            to_xz(0.0, v0), to_xz(W, v0), to_xz(W, v_apex), to_xz(0.0, v_apex)
        ], half_y=hy_arm)

        # Left jaw flanking the hollow triangle (inner wall is edge index 1: (0,v_apex)->(-U_open,v_tip))
        add_extruded_quad_prism(bm, [
            to_xz(-W, v_apex),
            to_xz(0.0, v_apex),
            to_xz(-U_open, v_tip),
            to_xz(-W, v_tip),
        ], half_y=hy_arm, inner_edge_indices=(1,))

        # Right jaw flanking the hollow triangle (inner wall is edge index 3: (+U_open,v_tip)->(0,v_apex))
        add_extruded_quad_prism(bm, [
            to_xz(0.0, v_apex),
            to_xz(W, v_apex),
            to_xz(W, v_tip),
            to_xz(U_open, v_tip),
        ], half_y=hy_arm, inner_edge_indices=(3,))

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Crisp 3D micro-bevel so golden edges gleam while keeping the hollow triangle razor-sharp!
    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=0.007,
        segments=2,
        profile=0.6,
        affect="EDGES",
        clamp_overlap=True,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_triangle_antigen_mesh(name="Antigen_Diphtheria_Triangle_Mesh"):
    """
    Small equilateral triangular prism antigen (petit triangle) congruent with the antibody's
    hollow triangle socket!
    Local coords: base at z=0 (width 2*0.063 along X), pointed apex at z=+0.162!
    """
    bm = bmesh.new()
    hy = 0.044
    bw = 0.063
    h = 0.162

    f0 = bm.verts.new(Vector((-bw, -hy, -0.015)))
    f1 = bm.verts.new(Vector((+bw, -hy, -0.015)))
    f2 = bm.verts.new(Vector((0.0, -hy, h)))

    b0 = bm.verts.new(Vector((-bw, +hy, -0.015)))
    b1 = bm.verts.new(Vector((+bw, +hy, -0.015)))
    b2 = bm.verts.new(Vector((0.0, +hy, h)))

    bm.faces.new((f0, f2, f1))
    bm.faces.new((b0, b1, b2))
    bm.faces.new((f0, f1, b1, b0))
    bm.faces.new((f1, f2, b2, b1))
    bm.faces.new((f2, f0, b0, b2))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=0.005,
        segments=2,
        profile=0.6,
        affect="EDGES",
        clamp_overlap=True,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_diphtheria_club_rod_mesh(name="Bacillus_Diphtheria_Mesh", half_len=0.28, base_r=0.175):
    """Corynebacterium diphtheriae: slightly club-shaped rod along local X axis."""
    bm = bmesh.new()
    n_rings, n_seg = 30, 28
    total_half = half_len + base_r
    rings = []
    lp, rp = None, None

    for i in range(n_rings + 1):
        t = i / n_rings
        x = -total_half + t * (2.0 * total_half)
        # Club swelling toward right pole (+X) characteristic of C. diphtheriae
        club = 1.0 + 0.14 * math.sin(t * math.pi * 0.85) + 0.08 * (t - 0.5)
        if i == 0:
            lp = bm.verts.new(Vector((x, 0.0, 0.0)))
        elif i == n_rings:
            rp = bm.verts.new(Vector((x, 0.0, 0.0)))
        else:
            if abs(x) <= half_len:
                r = base_r * club
            else:
                dx = abs(x) - half_len
                r = base_r * club * math.sqrt(max(0.0, 1.0 - min(1.0, dx / base_r) ** 2))
            ring = []
            for j in range(n_seg):
                th = (2.0 * math.pi * j) / n_seg
                n_val = noise.noise(Vector((x * 5.0, math.cos(th) * 3.0, math.sin(th) * 3.0)))
                rr = r * (1.0 + 0.035 * n_val)
                ring.append(bm.verts.new(Vector((x, rr * math.cos(th), rr * math.sin(th)))))
            rings.append(ring)

    for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((lp, rings[0][jn], rings[0][j]))
        bm.faces.new((rp, rings[-1][j], rings[-1][jn]))
    for ir in range(len(rings) - 1):
        r0, r1 = rings[ir], rings[ir + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_tetanus_drumstick_mesh(name="Bacillus_Tetanus_Mesh"):
    """
    Clostridium tetani: slender rod with unmistakable swollen spherical terminal endospore
    ('aspect en baguette de tambour') along local X axis!
    """
    bm = bmesh.new()
    n_rings, n_seg = 36, 28
    x_min, x_max = -0.46, +0.46
    rings = []
    lp, rp = None, None

    def tetanus_radius(x):
        # Rod from -0.46 to +0.20 (r ~ 0.115), terminal round drumstick spore centered at x = +0.30 (r ~ 0.215)
        spore_c = 0.29
        spore_r = 0.17
        rod_r = 0.112
        r_rod = 0.0
        if -0.46 < x < 0.34:
            if x < -0.35:
                dx = (-0.35 - x) / 0.11
                r_rod = rod_r * math.sqrt(max(0.0, 1.0 - dx * dx))
            else:
                r_rod = rod_r
        r_spore = 0.0
        if abs(x - spore_c) < spore_r:
            dx = (x - spore_c) / spore_r
            r_spore = 0.21 * math.sqrt(max(0.0, 1.0 - dx * dx))
        # Smooth maximum blend
        return max(r_rod, r_spore)

    for i in range(n_rings + 1):
        t = i / n_rings
        x = x_min + t * (x_max - x_min)
        if i == 0:
            lp = bm.verts.new(Vector((x_min, 0.0, 0.0)))
        elif i == n_rings:
            rp = bm.verts.new(Vector((x_max, 0.0, 0.0)))
        else:
            r = max(0.015, tetanus_radius(x))
            ring = []
            for j in range(n_seg):
                th = (2.0 * math.pi * j) / n_seg
                ring.append(bm.verts.new(Vector((x, r * math.cos(th), r * math.sin(th)))))
            rings.append(ring)

    for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((lp, rings[0][jn], rings[0][j]))
        bm.faces.new((rp, rings[-1][j], rings[-1][jn]))
    for ir in range(len(rings) - 1):
        r0, r1 = rings[ir], rings[ir + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_rbc_mesh(radius=0.48):
    C0, C1, C2 = 0.207, 2.002, -1.122
    n_u, n_v = 22, 40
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
            ring = [bm.verts.new(Vector((radius * rn * math.cos(2 * math.pi * iv / n_v),
                                         radius * rn * math.sin(2 * math.pi * iv / n_v),
                                         radius * zn))) for iv in range(n_v)]
            rings.append(ring)
    for iv in range(n_v):
        bm.faces.new((tp, rings[0][iv], rings[0][(iv + 1) % n_v]))
        bm.faces.new((rings[-1][iv], bp, rings[-1][(iv + 1) % n_v]))
    for ir in range(len(rings) - 1):
        for iv in range(n_v):
            ivn = (iv + 1) % n_v
            bm.faces.new((rings[ir][iv], rings[ir + 1][iv], rings[ir + 1][ivn], rings[ir][ivn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("RBC_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    return mesh


# ==============================================================================
# SCENE ASSEMBLY: LYMPHOCYTE B + AGGLUTINATION + TETANUS SPECIFICITY
# ==============================================================================

def align_z_in_xz_plane(dir_xz):
    """Returns Euler rotation around Y so local +Z points along dir_xz in the X-Z plane (keeping Y facing camera!)."""
    d = Vector((dir_xz.x, 0.0, dir_xz.z)).normalized()
    # Local +Z rotated by angle phi around Y goes to (sin(phi), 0, cos(phi))
    phi = math.atan2(d.x, d.z)
    return Euler((0.0, phi, 0.0), "XYZ")


def build_lymphocyte_b(coll, mats, ab_mesh):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=0.72)
    for v in bm.verts:
        d = v.co.normalized()
        nv1 = 1.0 - abs(noise.noise(d * 17.0 + Vector((1.4, 2.7, 0.9))))
        nv2 = noise.noise(d * 3.2)
        spike = (max(0.0, nv1) ** 3.5) * 0.085
        v.co = d * (0.71 + 0.03 * nv2 + spike)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("LB_Plasmocyte_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    lb = bpy.data.objects.new("LB_Lymphocyte_B", mesh)
    lb.data.materials.append(mats["lb"])
    link_to_collection(lb, coll)
    set_smooth(lb)

    # Internal large nucleus + glowing golden Golgi/ER antibody-production zone
    bm_n = bmesh.new()
    bmesh.ops.create_icosphere(bm_n, subdivisions=3, radius=0.46)
    bmesh.ops.recalc_face_normals(bm_n, faces=bm_n.faces)
    nm = bpy.data.meshes.new("LB_Nucleus_Mesh")
    bm_n.to_mesh(nm)
    bm_n.free()
    nuc = bpy.data.objects.new("LB_Nucleus", nm)
    nuc.parent = lb
    nuc.location = Vector((-0.10, 0.08, -0.05))
    nuc.data.materials.append(mats["lb_nuc"])
    link_to_collection(nuc, coll)
    set_smooth(nuc)

    # Secretory antibody vesicles glowing gold inside right side of LB cytoplasm
    bm_v = bmesh.new()
    bmesh.ops.create_icosphere(bm_v, subdivisions=2, radius=0.06)
    vm = bpy.data.meshes.new("LB_Vesicle_Mesh")
    bm_v.to_mesh(vm)
    bm_v.free()
    rng = random.Random(RANDOM_SEED + 3)
    for i in range(10):
        ves = bpy.data.objects.new(f"LB_SecretoryVesicle_{i:02d}", vm)
        ves.parent = lb
        ves.location = Vector((rng.uniform(0.18, 0.52), rng.uniform(-0.22, 0.15), rng.uniform(-0.28, 0.28)))
        ves.data.materials.append(mats["er_gold"])
        link_to_collection(ves, coll)
        set_smooth(ves)

    # 3 Membrane-bound B-cell receptors (surface Y antibodies) anchored cleanly on LB perimeter!
    bcr_angles = [math.radians(14), math.radians(92), math.radians(166)]
    for idx, ang in enumerate(bcr_angles):
        dir_out = Vector((math.sin(ang), 0.0, math.cos(ang)))
        bcr = bpy.data.objects.new(f"Anticorps_Membranaire_LB_{idx:02d}", ab_mesh)
        bcr.parent = lb
        bcr.scale = (0.58, 0.58, 0.58)
        bcr.location = dir_out * 0.90
        bcr.rotation_euler = align_z_in_xz_plane(dir_out)
        link_to_collection(bcr, coll)
        set_smooth(bcr)

    # Gentle alive drift of Lymphocyte B on left third
    p0 = Vector((-1.92, 0.85, 0.06))
    p1 = Vector((-1.82, 0.92, 0.10))
    for f, p, rz in ((FRAME_START, p0, -0.08), (HERO_FRAME, p1, 0.0), (FRAME_END, p1 + Vector((0.02, 0.03, 0.01)), 0.06)):
        lb.location = p
        lb.rotation_euler = Euler((0.0, 0.0, rz), "XYZ")
        lb.keyframe_insert(data_path="location", frame=f)
        lb.keyframe_insert(data_path="rotation_euler", frame=f)

    return lb


def build_humoral_specificity_actors(coll_hero, mats):
    ab_mesh = build_antibody_y_mesh()
    ab_mesh.materials.append(mats["ab_gold"])
    ab_mesh.materials.append(mats["ab_notch"])

    ag_tri_mesh = build_triangle_antigen_mesh()
    ag_tri_mesh.materials.append(mats["ag_diph"])

    diph_mesh = build_diphtheria_club_rod_mesh()
    diph_mesh.materials.append(mats["bac_diph"])

    tet_mesh = build_tetanus_drumstick_mesh()
    tet_mesh.materials.append(mats["bac_tet"])

    bm_sph = bmesh.new()
    bmesh.ops.create_icosphere(bm_sph, subdivisions=3, radius=0.068)
    bmesh.ops.recalc_face_normals(bm_sph, faces=bm_sph.faces)
    ag_sph_mesh = bpy.data.meshes.new("Antigen_Tetanus_Sphere_Mesh")
    bm_sph.to_mesh(ag_sph_mesh)
    bm_sph.free()
    ag_sph_mesh.materials.append(mats["ag_tet"])

    # 1. Lymphocyte B on left third
    build_lymphocyte_b(coll_hero, mats, ab_mesh)

    # 2. Central Agglutinated Diphtheria Complex:
    # Let's compute exact bridging geometry!
    # For an antibody of scale S=0.78 facing camera (local X-Z plane parallel to camera plane):
    # Each arm tip mouth is at v_tip = 0.40 * S = 0.312 along arm direction (+/- 40 deg from antibody +Z).
    # Let's place 3 Bridging Antibodies arranged symmetrically around cluster center C = (0.12, 0.80, -0.05)
    # pointing outward from 3 Diphtheria Bacteria arranged in a triangle, OR 2 horizontal/diagonal bridges
    # linking 3 Diphtheria Bacteria with 100% EXACT mathematical antigen-in-hollow-triangle docking!
    cluster_c = Vector((0.14, 0.80, -0.04))
    ab_scale = 0.82

    # Helper to compute world positions of Left & Right hollow-triangle mouths & arm axes for an antibody
    def antibody_arm_Tips(ab_pos, ab_phi_y, scale=ab_scale):
        tips = []
        for side in (-1.0, 1.0):
            total_phi = ab_phi_y + side * AB_ARM_ANGLE_RAD
            arm_dir = Vector((math.sin(total_phi), 0.0, math.cos(total_phi)))
            mouth_pos = ab_pos + arm_dir * (AB_ARM_LEN * scale)
            tips.append((mouth_pos, arm_dir))
        return tips  # [(left_mouth, left_dir), (right_mouth, right_dir)]

    # Place 3 Diphtheria Bacteria in a clear agglutinated rosette around cluster_c:
    # Bacterium 0 (Top-Center, horizontal), Bacterium 1 (Lower-Left, tilted), Bacterium 2 (Lower-Right, tilted)
    # AND let's compute 3 Bridging Antibodies that lock directly onto triangular antigens on pairs (0,1), (1,2), (2,0)!
    R_ring = 0.56
    bac_specs = [
        # (name, final_offset_from_cluster, rot_y_in_xz, start_extra_spread)
        ("BacDiph_01", Vector((0.0, -0.02, +0.52)), math.radians(8.0), Vector((-0.05, 0.0, +0.34))),
        ("BacDiph_02", Vector((-0.47, 0.02, -0.34)), math.radians(118.0), Vector((-0.30, 0.0, -0.26))),
        ("BacDiph_03", Vector((+0.50, 0.00, -0.32)), math.radians(-115.0), Vector((+0.32, 0.0, -0.24))),
    ]

    diph_objs = []
    ag_counter = 0

    for b_idx, (b_name, off_final, rot_pitch, spread_start) in enumerate(bac_specs):
        bac = bpy.data.objects.new(b_name, diph_mesh)
        link_to_collection(bac, coll_hero)
        set_smooth(bac, subsurf_render=1, subsurf_view=1)

        # Orient local X axis of club rod in the X-Z plane
        bac_rot = Euler((0.0, rot_pitch, 0.0), "XYZ")
        bac.rotation_euler = bac_rot

        # Decorate perimeter silhouette in X-Z plane with 7 protruding small TRIANGULAR antigens!
        # Perimeter of capsule (half_len=0.28, base_r=0.185) in local (x, z) plane:
        local_perimeter_angles = [0.42, 1.05, 1.65, 2.45, 3.65, 4.45, 5.40]
        for ang_p in local_perimeter_angles:
            ag_counter += 1
            lx = 0.36 * math.cos(ang_p)
            lz = 0.195 * math.sin(ang_p)
            # Outward normal on ellipse in local X-Z
            n_loc = Vector((lx / (0.44 ** 2), 0.0, lz / (0.20 ** 2))).normalized()
            ag = bpy.data.objects.new(f"AgDiph_Triangle_{ag_counter:02d}", ag_tri_mesh)
            ag.parent = bac
            ag.scale = (ab_scale, ab_scale, ab_scale)
            ag.location = Vector((lx, 0.0, lz))
            ag.rotation_euler = align_z_in_xz_plane(n_loc)
            link_to_collection(ag, coll_hero)
            set_smooth(ag)

        # Animate agglutination: slightly separated at Frame 1 -> locked together by Frame 54..96!
        p_final = cluster_c + off_final
        p_start = p_final + spread_start
        for f, p in ((FRAME_START, p_start), (52, p_final), (HERO_FRAME, p_final), (FRAME_END, p_final + Vector((0.02, 0.0, 0.01)))):
            bac.location = p
            bac.keyframe_insert(data_path="location", frame=f)

        diph_objs.append((bac, p_final))

    # 3 Bridging Golden Y-Antibodies locking pairs of Diphtheria Bacteria via exact congruent triangular antigens!
    bridge_specs = [
        # Bridge A: sits cleanly outside upper-left gap, arms pointing inward (+126 deg) bridging Bac 01 & Bac 02!
        ("Anticorps_Pont_01", Vector((-0.55, -0.06, +0.35)), 126.0, Vector((-0.85, -0.10, +0.10))),
        # Bridge B: sits cleanly outside upper-right gap, arms pointing inward (-124 deg) bridging Bac 01 & Bac 03!
        ("Anticorps_Pont_02", Vector((+0.57, -0.06, +0.36)), -124.0, Vector((-1.45, -0.15, +0.22))),
        # Bridge C: sits cleanly below cluster, arms pointing upward (+1 deg) bridging Bac 02 & Bac 03!
        ("Anticorps_Pont_03", Vector((+0.02, -0.05, -0.60)), 1.0, Vector((-1.15, -0.10, -0.12))),
    ]

    for br_idx, (ab_name, ab_off, phi_deg, start_off) in enumerate(bridge_specs):
        ab_obj = bpy.data.objects.new(ab_name, ab_mesh)
        ab_obj.scale = (ab_scale, ab_scale, ab_scale)
        link_to_collection(ab_obj, coll_hero)
        set_smooth(ab_obj)

        phi_rad = math.radians(phi_deg)
        ab_final_pos = cluster_c + ab_off
        ab_start_pos = ab_final_pos + start_off

        # Slight 3D tilt (6 deg around X) for rich golden specular catchlights!
        ab_rot_final = Euler((math.radians(6.0), phi_rad, 0.0), "XYZ")
        ab_rot_start = Euler((math.radians(14.0), phi_rad - 0.45, 0.0), "XYZ")

        for f, pos, rot in (
            (FRAME_START, ab_start_pos, ab_rot_start),
            (52, ab_final_pos, ab_rot_final),
            (HERO_FRAME, ab_final_pos, ab_rot_final),
            (FRAME_END, ab_final_pos + Vector((0.02, 0.0, 0.01)), ab_rot_final),
        ):
            ab_obj.location = pos
            ab_obj.rotation_euler = rot
            ab_obj.keyframe_insert(data_path="location", frame=f)
            ab_obj.keyframe_insert(data_path="rotation_euler", frame=f)

        # Place the EXACT docked triangular antigen inside BOTH hollow-triangle arms at final agglutinated pose
        # (parented to the nearest diphtheria bacterium so it rides with the bacterium into the antibody socket!)
        tips = antibody_arm_Tips(ab_final_pos, phi_rad, scale=ab_scale)
        for arm_i, (mouth_world, arm_dir) in enumerate(tips):
            ag_counter += 1
            # Find nearest diphtheria bacterium at final pose
            nearest_bac, nearest_bpos = min(diph_objs, key=lambda item: (item[1] - mouth_world).length)
            docked_ag = bpy.data.objects.new(f"AgDiph_Docked_{ag_counter:02d}", ag_tri_mesh)
            link_to_collection(docked_ag, coll_hero)
            set_smooth(docked_ag)
            docked_ag.scale = (ab_scale, ab_scale, ab_scale)

            # Antigen base sits right at mouth_world (+0.004 outward), apex points -arm_dir INTO the hollow triangle!
            ag_world_final = mouth_world + arm_dir * 0.004
            ag_rot = align_z_in_xz_plane(-arm_dir)
            docked_ag.rotation_euler = ag_rot

            # Track bacterium's delta motion from Frame 1 to Frame 52..96!
            nearest_spec = [s for s in bac_specs if s[0] == nearest_bac.name][0]
            b_spread = nearest_spec[3]
            for f, pos in (
                (FRAME_START, ag_world_final + b_spread),
                (52, ag_world_final),
                (HERO_FRAME, ag_world_final),
                (FRAME_END, ag_world_final + Vector((0.02, 0.0, 0.01))),
            ):
                docked_ag.location = pos
                docked_ag.keyframe_insert(data_path="location", frame=f)

    # 4. Free Secreted Anti-Diphtheria Antibodies (zero overlap, showcasing razor-sharp hollow triangles!)
    free_ab_specs = [
        ("Anticorps_Libre_01", Vector((-1.38, 0.55, 0.45)), Vector((-0.92, 0.35, 0.68)), 0.90, -18.0, 8.0),
        ("Anticorps_Libre_02", Vector((-1.45, 0.65, -0.45)), Vector((-0.96, 0.48, -0.78)), 0.86, 48.0, -8.0),
        ("Anticorps_Libre_03", Vector((-0.75, 0.60, 0.92)), Vector((-0.05, 0.52, 1.06)), 0.80, 12.0, 6.0),
        # Specificity demonstrator antibody facing Tetanus round antigens with clean non-fitting gap!
        ("Anticorps_Libre_04", Vector((+0.55, 0.62, 0.78)), Vector((+1.06, 0.65, 0.72)), 0.84, 112.0, 8.0),
    ]
    for name, p0, p_hero, sc, phi_deg, tilt_x_deg in free_ab_specs:
        fab = bpy.data.objects.new(name, ab_mesh)
        fab.scale = (sc, sc, sc)
        link_to_collection(fab, coll_hero)
        set_smooth(fab)
        p_end = p_hero + (p_hero - p0) * 0.38
        for f, pos, dphi in (
            (FRAME_START, p0, -0.25),
            (HERO_FRAME, p_hero, 0.0),
            (FRAME_END, p_end, +0.18),
        ):
            fab.location = pos
            fab.rotation_euler = Euler((math.radians(tilt_x_deg), math.radians(phi_deg) + dphi, 0.0), "XYZ")
            fab.keyframe_insert(data_path="location", frame=f)
            fab.keyframe_insert(data_path="rotation_euler", frame=f)

    # 5. Free NON-AGGLUTINATED Tetanus Bacteria on the right third (drumstick shape + SPHERICAL antigens!)
    tet_specs = [
        ("BacTet_Libre_01", Vector((+1.82, 0.86, +0.52)), math.radians(-22.0), Vector((+0.08, 0.0, +0.26))),
        ("BacTet_Libre_02", Vector((+1.76, 0.96, -0.62)), math.radians(34.0), Vector((-0.06, 0.0, -0.28))),
    ]
    tet_ag_idx = 0
    for t_name, p_hero, pitch_rad, drift_vec in tet_specs:
        tbac = bpy.data.objects.new(t_name, tet_mesh)
        link_to_collection(tbac, coll_hero)
        set_smooth(tbac, subsurf_render=1, subsurf_view=1)

        # Attach 8 clearly visible SPHERICAL antigens around the drumstick silhouette!
        tet_local_pts = [
            (-0.34, +0.125), (-0.12, +0.125), (+0.10, +0.130), (+0.30, +0.225),
            (+0.46, 0.0), (+0.30, -0.225), (+0.05, -0.125), (-0.24, -0.125),
        ]
        for lx, lz in tet_local_pts:
            tet_ag_idx += 1
            sag = bpy.data.objects.new(f"AgTet_Sphere_{tet_ag_idx:02d}", ag_sph_mesh)
            sag.parent = tbac
            sag.location = Vector((lx, 0.0, lz))
            link_to_collection(sag, coll_hero)
            set_smooth(sag)

        for f, pos, dp in (
            (FRAME_START, p_hero - drift_vec * 0.8, -0.16),
            (HERO_FRAME, p_hero, 0.0),
            (FRAME_END, p_hero + drift_vec * 0.6, +0.14),
        ):
            tbac.location = pos
            tbac.rotation_euler = Euler((0.0, pitch_rad + dp, 0.0), "XYZ")
            tbac.keyframe_insert(data_path="location", frame=f)
            tbac.keyframe_insert(data_path="rotation_euler", frame=f)


def build_background_rbcs(coll_rbc, mat_rbc):
    rbc_mesh = build_rbc_mesh(radius=0.48)
    rbc_mesh.materials.append(mat_rbc)
    rng = random.Random(RANDOM_SEED + 55)

    placed = []
    # Background erythrocytes (y >= 2.6 so ZERO RBC ever blocks the foreground specificity diagram!)
    # Plus 1 soft foreground corner bokeh RBC far lower-left
    fg_rbc = bpy.data.objects.new("RBC_00", rbc_mesh)
    link_to_collection(fg_rbc, coll_rbc)
    set_smooth(fg_rbc, subsurf_render=1, subsurf_view=1)
    for f, yv in ((FRAME_START, -2.5), (FRAME_END, -1.5)):
        fg_rbc.location = Vector((-2.15, yv, -1.12))
        fg_rbc.rotation_euler = Euler((0.8, 0.4 + 0.2 * (f / 96.0), 0.3), "XYZ")
        fg_rbc.keyframe_insert(data_path="location", frame=f)
        fg_rbc.keyframe_insert(data_path="rotation_euler", frame=f)

    count = 1
    for _ in range(300):
        if count >= 28:
            break
        ym = rng.uniform(2.8, 15.5)
        rf = math.sqrt(rng.uniform(0.05, 0.76))
        th = rng.uniform(0, 6.28)
        c, right, up, _ = vessel_frame(ym)
        pt = c + (VESSEL_RADIUS - 0.62) * rf * (math.cos(th) * right + math.sin(th) * up)
        if any((pt - p).length < 0.85 for p in placed):
            continue
        placed.append(pt)

        rbc = bpy.data.objects.new(f"RBC_{count:02d}", rbc_mesh)
        sc = rng.uniform(0.92, 1.08)
        rbc.scale = (sc, sc, sc)
        link_to_collection(rbc, coll_rbc)
        set_smooth(rbc)

        rot0 = Vector((rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)))
        travel = 3.6 * (1.0 - 0.55 * rf * rf)
        for frac, f in ((0.0, FRAME_START), (1.0, FRAME_END)):
            yk = ym + (frac - 0.5) * travel
            ck, rk, uk, _ = vessel_frame(yk)
            rbc.location = ck + (VESSEL_RADIUS - 0.62) * rf * (math.cos(th) * rk + math.sin(th) * uk)
            rbc.rotation_euler = Euler((rot0.x + 0.7 * frac, rot0.y - 0.6 * frac, rot0.z + 0.5 * frac), "XYZ")
            rbc.keyframe_insert(data_path="location", frame=f)
            rbc.keyframe_insert(data_path="rotation_euler", frame=f)
        count += 1


# ==============================================================================
# LIGHTING, CAMERA & FAST CYCLES AGX SETUP
# ==============================================================================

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
    world = scene.world or bpy.data.worlds.new("World_Scene2")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.022, 0.0015, 0.0025, 1.0)
        bg.inputs["Strength"].default_value = 0.42

    # Key light sculpting the LB, Y-antibodies (hollow triangle relief!) & bacterial cluster
    add_area_light("Light_Key_Main", coll_lights, Vector((-1.1, -2.4, 1.55)), Vector((0.0, 0.80, 0.0)), 38.0, (1.0, 0.97, 0.92), size=1.4, spread_deg=74.0)
    # Right fill/sculpt on Tetanus bacteria & specificity zone
    add_area_light("Light_Fill_Right", coll_lights, Vector((1.85, -2.1, 0.85)), Vector((1.45, 0.90, 0.0)), 22.0, (0.95, 0.92, 1.0), size=1.3, spread_deg=78.0)
    # Cool microscope rim from upper-back
    add_area_light("Light_Rim_Cool", coll_lights, Vector((0.0, 3.6, 1.75)), Vector((0.0, 0.85, 0.0)), 48.0, (0.76, 0.90, 1.0), size=1.8, spread_deg=88.0)
    # Ruby tunnel transillumination
    add_area_light("Light_Tunnel_Ruby1", coll_lights, vessel_center(7.0), Vector((0.0, 1.2, 0.0)), 95.0, (1.0, 0.12, 0.06), size=2.4, spread_deg=118.0)
    add_area_light("Light_Tunnel_Ruby2", coll_lights, vessel_center(14.5), vessel_center(7.0), 130.0, (1.0, 0.09, 0.04), size=2.8, spread_deg=135.0)

    focus_empty = bpy.data.objects.new("Focus_Specificity_Plane", None)
    focus_empty.location = Vector((0.0, 0.78, 0.0))
    link_to_collection(focus_empty, coll_cam)

    cam_data = bpy.data.cameras.new("Cam_Scene2_Specificity")
    cam_data.lens = 40.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus_empty
    # f/2.8 keeps the entire focal plane (LB, Antibodies, Diphtheria & Tetanus bacteria) razor-sharp while blurring deep RBC background!
    cam_data.dof.aperture_fstop = 2.8
    cam_data.dof.aperture_blades = 7

    cam = bpy.data.objects.new("Cam_Scene2_Specificity", cam_data)
    link_to_collection(cam, coll_cam)
    scene.camera = cam

    p_cam0 = Vector((-0.02, -5.35, 0.08))
    p_cam1 = Vector((0.02, -5.05, 0.06))
    aim = Vector((0.02, 0.85, -0.02))
    for f, pc in ((FRAME_START, p_cam0), (FRAME_END, p_cam1)):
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
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 2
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
    mix_m.inputs[2].default_value = (0.045, 0.003, 0.004, 1.0)
    cnt.links.new(mm.outputs["Value"], mix_m.inputs[0])
    cnt.links.new(rl.outputs["Image"], mix_m.inputs[1])

    glare = cnt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    glare.threshold = 1.20
    glare.mix = -0.80
    glare.size = 6
    cnt.links.new(mix_m.outputs["Image"], glare.inputs["Image"])

    comp = cnt.nodes.new("CompositorNodeComposite")
    cnt.links.new(glare.outputs["Image"], comp.inputs["Image"])


def main():
    reset_scene()
    c_set = ensure_collection("01_Vessel")
    c_hero = ensure_collection("02_Humoral_Specificity")
    c_rbc = ensure_collection("03_RBC_Background")
    c_lgt = ensure_collection("04_Lights")
    c_cam = ensure_collection("05_Camera")

    mats = {
        "endo": create_endothelium_material(),
        "rbc": create_rbc_material(),
        "lb": create_lymphocyte_b_material(),
        "lb_nuc": create_organelle_material("Mat_LB_Nucleus", (0.07, 0.14, 0.34), 0.25),
        "er_gold": create_organelle_material("Mat_LB_GoldVesicle", (0.95, 0.68, 0.18), 0.85),
        "ab_gold": create_antibody_material(),
        "ab_notch": create_antibody_notch_material(),
        "bac_diph": create_diphtheria_bacteria_material(),
        "ag_diph": create_diphtheria_antigen_material(),
        "bac_tet": create_tetanus_bacteria_material(),
        "ag_tet": create_tetanus_antigen_material(),
    }

    build_vessel_tunnel(c_set, mats["endo"])
    setup_stage(c_lgt, c_cam)
    build_humoral_specificity_actors(c_hero, mats)
    build_background_rbcs(c_rbc, mats["rbc"])

    for action in bpy.data.actions:
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"

    bpy.context.scene.frame_set(HERO_FRAME)
    bpy.context.view_layer.update()
    print(f"SCENE2_READY: objects={len(bpy.data.objects)}, frame={HERO_FRAME}")


main()
