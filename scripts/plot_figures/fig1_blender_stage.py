#!/usr/bin/env python3
"""Blender 5.2.3 LTS 2.5D High-Key Matte-Clay Architectural Stage for Figure 1 (Teaser v2).

Intuitive, self-explanatory physical metaphors (zero abstract glass walls or mystery spheres!):
  1. Left Zone (Noisy Multi-Domain Input + K=10 Support Fan):
     - Front hero DIOR slab flooded with dashed charcoal false alarms (F1 = 0.00)
     - Compact elevated K=10 Support Reference Fan (3 stepped mini-cards) hovering cleanly
       at top-left with a solid pine anchor rail ("10-Shot Support Only · 0 Gradients")
  2. Center Zone (3 Concrete Physical Mechanisms Readable in 3 Seconds):
     - Mechanism A: 3-Channel Support Reliability Equalizer (MP-DLDA + PU-LOO-Gate)
       Three horizontal proposal tracks running under 3 matte-clay equalizer sliders:
       Noisy Text track choked LOW (charcoal), Visual & Rescue tracks boosted HIGH (deep pine)!
     - Mechanism B: 3D Nested Box-Tightening Aperture (S-BMA)
       Sculpted outer loose charcoal frame visibly cinching inward to a razor-tight pine frame!
     - Mechanism C: 2-Way Y-Fork Selective Switch (VS-U-Judge 8B)
       Upper express bypass rail (0-VLM SKIP for saturated domains) + lower compact single-GPU
       8B optical prism lens (selective OCR & disambiguation for ambiguous proposals)!
  3. Right Zone (Unoccluded Dual Calibrated Breakthrough):
     - Front-left DIOR slab (surgical solid pine lock, F1 = 1.00)
     - Cleanly staggered Water-Meter slab to its right (exposed digit window, F1 = 0.61, +30.9 mAP)

Outputs into figures/fig1_components/:
  - backdrop_preview.png / backdrop_raw.png (600 DPI = 4110 x 2250 px)
  - scene_anchors.json (exact 3D->2D camera projections for pure-vector SVG overlays)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector
from bpy_extras.object_utils import world_to_camera_view
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIS_RAW = ROOT / "experiments" / "visual_cases" / "raw"
VIS_BOXES = ROOT / "experiments" / "visual_cases" / "visual_cases_boxes.json"
COMP_DIR = ROOT / "figures" / "fig1_components"
COMP_DIR.mkdir(parents=True, exist_ok=True)


def srgb_to_linear(hex_str: str) -> tuple[float, float, float, float]:
    h = hex_str.lstrip("#")
    r, g, b = [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    def c(v):
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return (c(r), c(g), c(b), 1.0)


def make_matte_material(name: str, hex_col: str, roughness: float = 0.80,
                        spec: float = 0.18, transmission: float = 0.0, alpha: float = 1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = srgb_to_linear(hex_col)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if transmission > 0.0 and "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.25
    return mat


def make_image_material(name: str, img_path: Path, emission_strength: float = 0.40):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(img_path))
    tex.extension = "CLIP"
    bsdf.inputs["Roughness"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.12
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def add_beveled_box(name: str, loc: tuple[float, float, float], size: tuple[float, float, float],
                    rot_deg: tuple[float, float, float], mat, bevel_w: float = 0.025):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel_w > 0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = bevel_w
        bev.segments = 3
    obj.data.materials.append(mat)
    return obj


def add_hollow_frame(name: str, center: tuple[float, float, float], width: float, height: float,
                     bar_thick: float, depth: float, rot_deg: tuple[float, float, float], mat) -> None:
    """Build a crisp 3D hollow rectangular caliper frame (4 beveled bars) for S-BMA aperture."""
    rot_e = Euler([math.radians(a) for a in rot_deg], "XYZ")
    R = rot_e.to_matrix()
    c = Vector(center)
    hw, hh = width / 2.0, height / 2.0
    bars = [
        ("top", (0, 0,  hh - bar_thick / 2), (width, depth, bar_thick)),
        ("bot", (0, 0, -hh + bar_thick / 2), (width, depth, bar_thick)),
        ("lft", (-hw + bar_thick / 2, 0, 0), (bar_thick, depth, height - 2 * bar_thick)),
        ("rgt", ( hw - bar_thick / 2, 0, 0), (bar_thick, depth, height - 2 * bar_thick)),
    ]
    for tag, off, sz in bars:
        wpos = c + R @ Vector(off)
        add_beveled_box(f"{name}_{tag}", tuple(wpos), sz, rot_deg, mat, bevel_w=min(0.010, bar_thick * 0.28))


def add_photo_slab(name: str, center: tuple[float, float, float], width: float, height: float,
                   thickness: float, rot_deg: tuple[float, float, float],
                   frame_mat, img_path: Path, trim_mat=None) -> dict:
    frame = add_beveled_box(f"{name}_frame", center, (width + 0.09, thickness, height + 0.09), rot_deg, frame_mat, bevel_w=0.022)
    rot_e = Euler([math.radians(a) for a in rot_deg], "XYZ")
    R = rot_e.to_matrix()

    if trim_mat is not None:
        offset_local = Vector((0.0, -thickness * 0.52, -(height * 0.5 + 0.032)))
        offset_world = Vector(center) + R @ offset_local
        add_beveled_box(f"{name}_trim", tuple(offset_world), (width + 0.08, 0.024, 0.036), rot_deg, trim_mat, bevel_w=0.008)

    front_offset = Vector((0.0, -(thickness * 0.5 + 0.004), 0.0))
    plane_center = Vector(center) + R @ front_offset

    mesh = bpy.data.meshes.new(f"{name}_face_mesh")
    hw, hh = width / 2.0, height / 2.0
    local_verts = [
        Vector((-hw, 0.0, -hh)),
        Vector(( hw, 0.0, -hh)),
        Vector(( hw, 0.0,  hh)),
        Vector((-hw, 0.0,  hh)),
    ]
    mesh.from_pydata([tuple(v) for v in local_verts], [], [(0, 1, 2, 3)])
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for i, loop in enumerate(mesh.loops):
        uv_layer.data[i].uv = uvs[loop.vertex_index]
    mesh.update()

    face_obj = bpy.data.objects.new(f"{name}_face", mesh)
    bpy.context.collection.objects.link(face_obj)
    face_obj.location = plane_center
    face_obj.rotation_euler = rot_e
    face_obj.data.materials.append(make_image_material(f"{name}_img_mat", img_path, emission_strength=0.42))

    world_tl = plane_center + R @ Vector((-hw, -0.005,  hh))
    world_tr = plane_center + R @ Vector(( hw, -0.005,  hh))
    world_br = plane_center + R @ Vector(( hw, -0.005, -hh))
    world_bl = plane_center + R @ Vector((-hw, -0.005, -hh))
    return {
        "frame": frame,
        "face": face_obj,
        "plane_center": plane_center,
        "R": R,
        "width": width,
        "height": height,
        "corners_world": [world_tl, world_tr, world_br, world_bl],
    }


def project_pt(scene, cam, pt: Vector) -> list[float]:
    co = world_to_camera_view(scene, cam, pt)
    return [round(float(co.x), 5), round(float(1.0 - co.y), 5)]


def project_box_on_slab(scene, cam, slab: dict, box_xyxy: list[float], orig_sz: tuple[int, int]) -> list[list[float]]:
    ow, oh = float(orig_sz[0]), float(orig_sz[1])
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    u1, u2 = x1 / ow, x2 / ow
    v1, v2 = 1.0 - y1 / oh, 1.0 - y2 / oh
    w, h = slab["width"], slab["height"]
    R = slab["R"]
    pc = slab["plane_center"]

    def uv_to_world(u: float, v: float) -> Vector:
        return pc + R @ Vector(((u - 0.5) * w, -0.012, (v - 0.5) * h))

    pts3d = [uv_to_world(u1, v1), uv_to_world(u2, v1), uv_to_world(u2, v2), uv_to_world(u1, v2)]
    return [project_pt(scene, cam, p) for p in pts3d]


def build_scene(preview: bool = False) -> None:
    clear_scene()
    scene = bpy.context.scene

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = True
        scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.cycles.use_denoising = True
    scene.cycles.samples = 40 if preview else 128
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 4
    scene.cycles.transmission_bounces = 6

    W_PX, H_PX = (1370, 750) if preview else (4110, 2250)
    scene.render.resolution_x = W_PX
    scene.render.resolution_y = H_PX
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.24

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = srgb_to_linear("#F6F8F8")
    bg.inputs["Strength"].default_value = 0.56

    # Locked S12 Cohere Pine + Archival Matte-Clay Material Palette (strictly <= 1 chromatic hue!)
    mat_floor = make_matte_material("Clay_Floor", "#F4F5F6", roughness=0.88, spec=0.10)
    mat_grid = make_matte_material("Clay_Grid", "#DFE2E5", roughness=0.90, spec=0.05)
    mat_clay_light = make_matte_material("Clay_White", "#F2F3F4", roughness=0.78, spec=0.18)
    mat_clay_mid = make_matte_material("Clay_Mid", "#D4D8DC", roughness=0.80, spec=0.15)
    mat_clay_slate = make_matte_material("Clay_Slate", "#8A9098", roughness=0.78, spec=0.16)
    mat_charcoal = make_matte_material("Clay_Charcoal", "#353940", roughness=0.74, spec=0.22)
    mat_pine_hero = make_matte_material("Clay_PineHero", "#005446", roughness=0.70, spec=0.24)
    mat_pine_dark = make_matte_material("Clay_PineDark", "#00332B", roughness=0.68, spec=0.24)
    mat_pine_mid = make_matte_material("Clay_PineMid", "#6FA69C", roughness=0.74, spec=0.20)
    mat_pine_tint = make_matte_material("Clay_PineTint", "#D8EAE7", roughness=0.78, spec=0.16)

    # =========================================================================
    # 1. Seamless Studio Floor (size=180 eliminates top horizon stripe!) + Subtle Grid
    # =========================================================================
    bpy.ops.mesh.primitive_plane_add(size=180.0, location=(0.0, 20.0, 0.0))
    bpy.context.active_object.data.materials.append(mat_floor)

    for gx in np.arange(-8.0, 8.5, 1.0):
        add_beveled_box(f"GridX_{gx:.1f}", (float(gx), 0.5, 0.002), (0.012, 11.0, 0.004), (0, 0, 0), mat_grid, bevel_w=0.0)
    for gy in np.arange(-4.5, 5.5, 1.0):
        add_beveled_box(f"GridY_{gy:.1f}", (0.0, float(gy), 0.002), (16.5, 0.012, 0.004), (0, 0, 0), mat_grid, bevel_w=0.0)

    # Three clean architectural stage plinths
    add_beveled_box("Plinth_L", (-3.55, -0.05, 0.03), (2.25, 1.95, 0.06), (0, 0, 0), mat_clay_light, bevel_w=0.018)
    add_beveled_box("Plinth_C", (-0.12,  0.02, 0.03), (3.85, 2.15, 0.06), (0, 0, 0), mat_clay_light, bevel_w=0.018)
    add_beveled_box("Plinth_R", ( 3.42, -0.05, 0.03), (2.65, 1.95, 0.06), (0, 0, 0), mat_clay_light, bevel_w=0.018)

    dior_img = VIS_RAW / "cdfsod_DIOR_succ_01_id6861.png"
    wm_img = VIS_RAW / "rf20vl_water-meter_succ_01_id40.png"
    art_img = VIS_RAW / "cdfsod_ArTaxOr_succ_01_id396f04c06c2df2788613ee746dba62ac.png"

    # =========================================================================
    # 2. ZONE 1 (LEFT): Uncalibrated Collapse (DIOR Raw FP) + K=10 Support Fan
    # =========================================================================
    # Front Hero Left Slab: DIOR aerial (shows 6 chaotic dashed charcoal FP boxes -> F1 0.00)
    slab_l_hero = add_photo_slab(
        "Left_DIOR_Hero", (-3.62, -0.22, 0.84), width=1.48, height=1.48, thickness=0.08,
        rot_deg=(-5, 0, 10), frame_mat=mat_clay_light, img_path=dior_img, trim_mat=mat_charcoal,
    )
    # Compact rear K=10 Support Deck peeking cleanly at right edge of left plinth
    slab_sup_1 = add_photo_slab(
        "Support_Card_1", (-2.64, 0.50, 0.92), width=0.66, height=0.66, thickness=0.045,
        rot_deg=(-5, 0, 10), frame_mat=mat_pine_tint, img_path=art_img, trim_mat=mat_pine_hero,
    )
    slab_sup_2 = add_photo_slab(
        "Support_Card_2", (-2.82, 0.64, 1.08), width=0.60, height=0.60, thickness=0.04,
        rot_deg=(-5, 0, 10), frame_mat=mat_pine_tint, img_path=wm_img,
    )

    # =========================================================================
    # 3. ZONE 2 (CENTER): 3 INTUITIVE PHYSICAL MECHANISMS (Equalizer -> Caliper -> Y-Switch)
    # =========================================================================
    # --- Mechanism A (x = -1.35): 3-Channel Support Reliability Equalizer (MP-DLDA + PU-LOO-Gate) ---
    # Sleek matte-clay equalizer console with 3 vertical calibrated reliability columns:
    #   Col 1 (Noisy Text): choked LOW in dark charcoal (reliability suppressed!)
    #   Col 2 (Visual Prototypes): boosted MID-HIGH in sage-pine
    #   Col 3 (Purified Support-Verified): boosted FULL HIGH in deep pine!
    eq_x, eq_y = -1.38, -0.05
    add_beveled_box("EQ_Base", (eq_x, eq_y, 0.14), (1.06, 0.72, 0.16), (0, 0, 6), mat_clay_mid, bevel_w=0.018)
    # Three recessed track slots + 3 unmistakable vertical reliability slider bars
    eq_bars = [
        (-0.32, 0.34, mat_charcoal),   # Noisy text branch -> suppressed low!
        ( 0.00, 0.78, mat_pine_mid),   # Multi-scale rescue -> medium-high
        ( 0.32, 1.18, mat_pine_hero),  # Purified MP-DLDA -> boosted highest!
    ]
    rot6 = Euler((0, 0, math.radians(6)), "XYZ").to_matrix()
    for bi, (dx, bh, bmat) in enumerate(eq_bars):
        # Back vertical guide track (tall light-gray slot)
        t_pos = Vector((eq_x, eq_y, 0.84)) + rot6 @ Vector((dx, 0.10, 0.0))
        add_beveled_box(f"EQ_Track_{bi}", tuple(t_pos), (0.06, 0.05, 1.24), (0, 0, 6), mat_clay_light, bevel_w=0.008)
        # Foreground solid indicator bar rising to exact reliability height
        b_pos = Vector((eq_x, eq_y, 0.22 + bh / 2.0)) + rot6 @ Vector((dx, -0.02, 0.0))
        add_beveled_box(f"EQ_Bar_{bi}", tuple(b_pos), (0.20, 0.20, bh), (0, 0, 6), bmat, bevel_w=0.022)
        # Crisp white horizontal slider cap at top of bar (like a real precision audio/optical fader!)
        c_pos = Vector((eq_x, eq_y, 0.22 + bh + 0.03)) + rot6 @ Vector((dx, -0.04, 0.0))
        add_beveled_box(f"EQ_Cap_{bi}", tuple(c_pos), (0.24, 0.24, 0.045), (0, 0, 6), mat_clay_light, bevel_w=0.008)

    # --- Mechanism B (x = -0.05): 3D Nested Box-Tightening Aperture (S-BMA) ---
    # Outer loose charcoal wireframe frame + inner razor-tight pine frame (instantly reads "box tightening"!)
    cal_x, cal_y, cal_z = -0.02, -0.10, 0.82
    add_beveled_box("Caliper_Foot", (cal_x, cal_y, 0.11), (1.05, 0.42, 0.10), (0, 0, 4), mat_clay_mid, bevel_w=0.015)
    # Outer loose box (charcoal matte, larger & slightly behind)
    add_hollow_frame("SBMA_Outer", (cal_x, cal_y + 0.08, cal_z), width=0.96, height=1.18,
                     bar_thick=0.055, depth=0.055, rot_deg=(0, 0, 4), mat=mat_charcoal)
    # Inner tightened box (deep pine matte, snugly nested inside & slightly proud toward camera!)
    add_hollow_frame("SBMA_Inner", (cal_x, cal_y - 0.07, cal_z), width=0.60, height=0.76,
                     bar_thick=0.068, depth=0.075, rot_deg=(0, 0, 4), mat=mat_pine_hero)

    # --- Mechanism C (x = +1.18): Compact Single-GPU 8B Selective Prism (VS-U-Judge) ---
    # Sits low so the upper "0-VLM Express Bypass (SKIP)" highway visibly flies OVER it!
    j_x, j_y = 1.18, -0.22
    add_beveled_box("Judge_Plinth", (j_x, j_y, 0.22), (0.76, 0.58, 0.32), (0, 0, -4), mat_clay_light, bevel_w=0.024)
    add_beveled_box("Judge_Core",   (j_x, j_y, 0.44), (0.68, 0.50, 0.15), (0, 0, -4), mat_pine_dark, bevel_w=0.016)
    add_beveled_box("Judge_Top",    (j_x, j_y, 0.56), (0.60, 0.44, 0.10), (0, 0, -4), mat_clay_light, bevel_w=0.018)

    # =========================================================================
    # 4. ZONE 3 (RIGHT): UNOCCLUDED DUAL RECOVERY (DIOR + Water-Meter Side-by-Side!)
    # =========================================================================
    # Staggered side-by-side in crisp 2.5D echelon -> ZERO occlusion of Water-Meter digits!
    slab_r_dior = add_photo_slab(
        "Right_DIOR_Hero", (2.72, -0.24, 0.84), width=1.30, height=1.30, thickness=0.08,
        rot_deg=(-5, 0, -8), frame_mat=mat_clay_light, img_path=dior_img, trim_mat=mat_pine_hero,
    )
    slab_r_wm = add_photo_slab(
        "Right_WaterMeter_Hero", (4.18, 0.06, 0.80), width=1.20, height=1.20, thickness=0.075,
        rot_deg=(-5, 0, -10), frame_mat=mat_clay_light, img_path=wm_img, trim_mat=mat_pine_dark,
    )

    # =========================================================================
    # 5. Studio Lighting (Crisp raking sun + clean soft fill)
    # =========================================================================
    bpy.ops.object.light_add(type="SUN", location=(5.5, -7.5, 9.0))
    sun = bpy.context.active_object
    sun.data.energy = 3.2
    sun.data.angle = math.radians(4.0)
    sun.rotation_euler = Euler((math.radians(42), math.radians(15), math.radians(-30)), "XYZ")

    bpy.ops.object.light_add(type="AREA", location=(-6.5, -5.0, 5.5))
    fill = bpy.context.active_object
    fill.data.energy = 260.0
    fill.data.size = 6.0
    fill.rotation_euler = Euler((math.radians(52), 0, math.radians(-42)), "XYZ")

    # =========================================================================
    # 6. Camera: Wide Elevated 3/4 Perspective showing all 3 zones in y = 0.14..0.47
    # =========================================================================
    bpy.ops.object.camera_add(location=(0.08, -13.6, 3.85))
    cam = bpy.context.active_object
    scene.camera = cam
    cam.data.lens = 45.5
    cam.data.sensor_width = 36.0
    target = Vector((0.08, 0.0, -0.44))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()

    # =========================================================================
    # 7. Project exact 3D->2D anchors & real AE100 detection boxes
    # =========================================================================
    vboxes = json.loads(VIS_BOXES.read_text(encoding="utf-8"))["cases"]
    c_dior = vboxes["cdfsod_DIOR_succ_01_id6861"]
    c_wm = vboxes["rf20vl_water-meter_succ_01_id40"]

    anchors = {
        "resolution": [W_PX, H_PX],
        "slabs": {
            "left_dior_corners": [project_pt(scene, cam, p) for p in slab_l_hero["corners_world"]],
            "right_dior_corners": [project_pt(scene, cam, p) for p in slab_r_dior["corners_world"]],
            "right_wm_corners": [project_pt(scene, cam, p) for p in slab_r_wm["corners_world"]],
            "sup1_corners": [project_pt(scene, cam, p) for p in slab_sup_1["corners_world"]],
        },
        "key_points": {
            "left_dior_base": project_pt(scene, cam, Vector((-3.62, -0.22, 0.05))),
            "sup_top": project_pt(scene, cam, Vector((-2.85, 0.60, 1.48))),
            "eq_top": project_pt(scene, cam, Vector((eq_x, eq_y, 1.52))),
            "eq_base": project_pt(scene, cam, Vector((eq_x, eq_y, 0.06))),
            "eq_bar0_top": project_pt(scene, cam, Vector((eq_x - 0.32, eq_y, 0.62))),
            "eq_bar2_top": project_pt(scene, cam, Vector((eq_x + 0.32, eq_y, 1.46))),
            "cal_top": project_pt(scene, cam, Vector((cal_x, cal_y, 1.44))),
            "cal_base": project_pt(scene, cam, Vector((cal_x, cal_y, 0.06))),
            "cal_outer_tr": project_pt(scene, cam, Vector((cal_x + 0.45, cal_y + 0.05, cal_z + 0.55))),
            "cal_inner_tr": project_pt(scene, cam, Vector((cal_x + 0.28, cal_y - 0.08, cal_z + 0.35))),
            "cal_outer_bl": project_pt(scene, cam, Vector((cal_x - 0.45, cal_y + 0.05, cal_z - 0.55))),
            "cal_inner_bl": project_pt(scene, cam, Vector((cal_x - 0.28, cal_y - 0.08, cal_z - 0.35))),
            "judge_top": project_pt(scene, cam, Vector((j_x, j_y, 0.66))),
            "judge_base": project_pt(scene, cam, Vector((j_x, j_y, 0.06))),
            "right_dior_base": project_pt(scene, cam, Vector((2.82, -0.24, 0.05))),
            "right_wm_base": project_pt(scene, cam, Vector((4.12, 0.12, 0.05))),
            # Connecting flow paths
            "flow_in_to_eq": [
                project_pt(scene, cam, Vector((-2.72, -0.20, 0.78))),
                project_pt(scene, cam, Vector((-1.98, -0.10, 0.78))),
            ],
            "flow_eq_to_cal": [
                project_pt(scene, cam, Vector((-0.82, -0.06, 0.84))),
                project_pt(scene, cam, Vector((-0.56, -0.08, 0.84))),
            ],
            "flow_cal_to_judge": [
                project_pt(scene, cam, Vector((0.46, -0.14, 0.62))),
                project_pt(scene, cam, Vector((0.76, -0.20, 0.46))),
            ],
            "flow_judge_to_out": [
                project_pt(scene, cam, Vector((1.58, -0.22, 0.48))),
                project_pt(scene, cam, Vector((2.08, -0.24, 0.68))),
            ],
            "skip_highway": [
                project_pt(scene, cam, Vector((0.46, -0.06, 1.08))),
                project_pt(scene, cam, Vector((1.25, -0.06, 1.32))),
                project_pt(scene, cam, Vector((2.08, -0.16, 1.06))),
            ],
        },
        "projected_boxes": {
            "left_dior_raw_fp": [
                project_box_on_slab(scene, cam, slab_l_hero, b, tuple(c_dior["orig_size"]))
                for b in c_dior["raw_text"]["boxes_xyxy"][:6]
            ],
            "right_dior_8b_tp": [
                project_box_on_slab(scene, cam, slab_r_dior, b, tuple(c_dior["orig_size"]))
                for b in c_dior["full_8b"]["boxes_xyxy"][:3]
            ],
            "right_wm_8b_tp": [
                project_box_on_slab(scene, cam, slab_r_wm, b, tuple(c_wm["orig_size"]))
                for b in c_wm["full_8b"]["boxes_xyxy"][:8]
            ],
        },
    }
    (COMP_DIR / "scene_anchors.json").write_text(json.dumps(anchors, indent=2), encoding="utf-8")

    raw_out = COMP_DIR / ("backdrop_preview.png" if preview else "backdrop_raw.png")
    scene.render.filepath = str(raw_out)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {'PREVIEW' if preview else 'FINAL 600 DPI'}: {raw_out}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    build_scene(preview="--final" not in argv)
