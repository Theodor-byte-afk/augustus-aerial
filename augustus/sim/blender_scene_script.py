"""
Blender 4.5 Headless 3D-Szene für Augustus Aerial v2 (`augustus/sim/blender_scene_script.py`)
==============================================================================================
Aufruf via:
  blender --background --python augustus/sim/blender_scene_script.py -- --input traj.json --out-dir frames/

Rendert die exakten JuPedSim-Trajektorien (Weihnachtsmarkt-Engstelle, Buden, Gebäude,
Weihnachtsbaum, Abendbeleuchtung, echte 3D-Schatten & animierte 3D-Menschen mit Laufbewegung)
mit Blender 4.5 EEVEE Next in fotorealistischer Optik für echte YOLO/HeadYOLO/P2PNet/Pose-Tests!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


def _parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=16)
    return p.parse_args(argv)


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_mat(name: str, rgba, roughness: float = 0.75, metallic: float = 0.0, emission=None, emission_strength: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if emission is not None and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _make_cobble_mat():
    mat = bpy.data.materials.new(name="PlazaCobble")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.14, 0.145, 0.16, 1.0)
    ramp.color_ramp.elements[1].color = (0.28, 0.27, 0.26, 1.0)
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.62
    return mat


def _add_box(name: str, loc, size, rot_z_deg: float, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size[0], size[1], size[2])
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    obj.data.materials.append(mat)
    return obj


def _build_environment(data: dict):
    # Bodenplatte (Kopfsteinpflaster)
    cobble = _make_cobble_mat()
    bpy.ops.mesh.primitive_plane_add(size=120.0, location=(0.0, 24.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "PlazaFloor"
    floor.data.materials.append(cobble)

    mat_bld = _make_mat("BuildingFacade", (0.42, 0.37, 0.31, 1.0), roughness=0.85)
    mat_bld_win = _make_mat("BuildingWindow", (0.95, 0.82, 0.55, 1.0), roughness=0.25, emission=(1.0, 0.85, 0.55, 1.0), emission_strength=2.2)
    mat_roof = _make_mat("RoofTile", (0.32, 0.13, 0.10, 1.0), roughness=0.75)
    mat_stall = _make_mat("StallWood", (0.24, 0.14, 0.08, 1.0), roughness=0.8)
    mat_awning_r = _make_mat("AwningRed", (0.48, 0.08, 0.08, 1.0), roughness=0.85)
    mat_awning_g = _make_mat("AwningGreen", (0.08, 0.28, 0.12, 1.0), roughness=0.85)
    mat_stall_glow = _make_mat("StallWarm", (0.98, 0.76, 0.38, 1.0), roughness=0.35, emission=(1.0, 0.78, 0.36, 1.0), emission_strength=4.2)
    mat_tree = _make_mat("PineTree", (0.05, 0.20, 0.08, 1.0), roughness=0.85)
    mat_trunk = _make_mat("TreeTrunk", (0.16, 0.10, 0.06, 1.0), roughness=0.9)
    mat_fence = _make_mat("MetalFence", (0.55, 0.58, 0.62, 1.0), roughness=0.4, metallic=0.8)
    mat_asphalt = _make_mat("RoadAsphalt", (0.10, 0.105, 0.115, 1.0), roughness=0.82)
    mat_bulb = _make_mat("FairyBulb", (1.0, 0.86, 0.50, 1.0), roughness=0.2, emission=(1.0, 0.86, 0.45, 1.0), emission_strength=10.0)
    mat_table = _make_mat("HighTable", (0.30, 0.19, 0.11, 1.0), roughness=0.75)

    is_full_market = (str(data.get("scenario", "")) == "weihnachtsmarkt_vollbetrieb")
    if is_full_market:
        # Zufahrtsstraße rechts + Ringstraße hinten (Asphalt mit klarer Kante)
        _add_box("RoadEast", (11.5, 20.0, 0.015), (6.5, 44.0, 0.03), 0.0, mat_asphalt)
        _add_box("RoadNorth", (0.0, 35.5, 0.015), (42.0, 6.0, 0.03), 0.0, mat_asphalt)
        # Absperrgitter entlang der Zufahrt (links/rechts am Markteingang)
        for fy in (7.5, 10.5, 13.5, 19.5, 22.5):
            _add_box(f"FenceE_{fy}", (7.6, fy, 0.55), (0.10, 2.2, 1.10), 0.0, mat_fence)
        for fx in (-6.0, -3.5):
            _add_box(f"FenceS_{fx}", (fx, 6.2, 0.55), (2.2, 0.10, 1.10), 0.0, mat_fence)
        # Glühwein-Stehtische vor den Buden
        for tx, ty in ((-4.2, 11.5), (-4.0, 15.0), (4.2, 12.0), (4.1, 21.5), (-3.9, 25.0)):
            bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.42, depth=0.06, location=(tx, ty, 1.08))
            bpy.context.active_object.data.materials.append(mat_table)
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.06, depth=1.08, location=(tx, ty, 0.54))
            bpy.context.active_object.data.materials.append(mat_fence)
        # Warme Lichterketten quer über die Budengasse
        for ly in (10.5, 16.5, 22.5, 28.5):
            for lx in (-4.8, -3.2, -1.6, 0.0, 1.6, 3.2, 4.8):
                sag = 0.45 * (1.0 - (lx / 5.2) ** 2)
                bpy.ops.mesh.primitive_uv_sphere_add(segments=6, ring_count=4, radius=0.11, location=(lx, ly, 4.9 - sag))
                bpy.context.active_object.data.materials.append(mat_bulb)

    stall_idx = 0
    for b in data.get("static_blocks", []):
        bid, kind, e, n, z0, w, l, h, yaw = b
        if kind == "tree":
            bpy.ops.mesh.primitive_cylinder_add(radius=0.38, depth=2.6, location=(e, n, 1.3))
            tr = bpy.context.active_object
            tr.data.materials.append(mat_trunk)
            bpy.ops.mesh.primitive_cone_add(radius1=w * 0.54, radius2=0.1, depth=h - 1.5, location=(e, n, 1.5 + (h - 1.5) * 0.5))
            cn = bpy.context.active_object
            cn.name = bid
            cn.data.materials.append(mat_tree)
            if is_full_market:
                # Lichterketten + Stern am Weihnachtsbaum
                for ring_i, rz in enumerate((3.0, 4.6, 6.2, 7.8)):
                    rad = max(0.4, (w * 0.52) * (1.0 - (rz - 1.5) / max(1.0, h - 1.5)) + 0.12)
                    for k in range(8):
                        ang = k * (2.0 * math.pi / 8.0) + ring_i * 0.4
                        bpy.ops.mesh.primitive_uv_sphere_add(segments=6, ring_count=4, radius=0.12, location=(e + rad * math.cos(ang), n + rad * math.sin(ang), rz))
                        bpy.context.active_object.data.materials.append(mat_bulb)
                bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.28, location=(e, n, h + 0.25))
                bpy.context.active_object.data.materials.append(mat_bulb)
        elif kind == "stall":
            stall_idx += 1
            _add_box(bid, (e, n, z0 + h * 0.5), (w, l, h), yaw, mat_stall)
            # Warmes Schaufenster-/Lichtband an der Budenfront (und zur Gassenmitte)
            _add_box(f"{bid}_glow", (e, n - l * 0.51, z0 + h * 0.55), (w * 0.82, 0.08, h * 0.38), yaw, mat_stall_glow)
            if is_full_market:
                side_x = e + (w * 0.51 if e < 0 else -w * 0.51)
                _add_box(f"{bid}_sideglow", (side_x, n, z0 + h * 0.56), (0.08, l * 0.78, h * 0.36), yaw, mat_stall_glow)
                awn_mat = mat_awning_r if (stall_idx % 2 == 0) else mat_awning_g
                _add_box(f"{bid}_awning", (side_x + (0.35 if e < 0 else -0.35), n, z0 + h * 0.84), (0.85, l * 0.90, 0.14), yaw, awn_mat)
            # Satteldach-Optik
            _add_box(f"{bid}_roof", (e, n, z0 + h + 0.25), (w + 0.55, l + 0.55, 0.48), yaw, mat_roof)
        else:
            _add_box(bid, (e, n, z0 + h * 0.5), (w, l, h), yaw, mat_bld)
            _add_box(f"{bid}_roof", (e, n, z0 + h + 0.6), (w + 0.4, l + 0.4, 1.2), yaw, mat_roof)
            if is_full_market and h >= 7.0:
                # Beleuchtete Fensterreihen an den Hintergrund-Gebäuden
                n_cols = max(2, int(w // 3.4))
                for r_z in (3.2, 6.2, 9.2):
                    if r_z + 1.2 >= h:
                        continue
                    for ci in range(n_cols):
                        wx = e - w * 0.4 + (ci + 0.5) * (w * 0.8 / n_cols)
                        _add_box(f"{bid}_w_{r_z}_{ci}", (wx, n - l * 0.51, r_z), (1.1, 0.08, 1.5), yaw, mat_bld_win)

    # Realistische Dämmerungs-/Abendbeleuchtung (gut sichtbar für VisDrone & P2PNet!)
    world = bpy.data.worlds.new("DuskWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.18, 0.26, 1.0)
        bg.inputs["Strength"].default_value = 1.15

    # Weiches Dämmerungs-Sonnenlicht (wirft realistische Menschen-Schatten auf dem Platz!)
    sun_d = bpy.data.lights.new(name="DuskSun", type="SUN")
    sun_d.energy = 2.6
    sun_d.color = (1.0, 0.90, 0.78)
    sun_obj = bpy.data.objects.new(name="DuskSun", object_data=sun_d)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = Euler((math.radians(48), math.radians(15), math.radians(-35)), "XYZ")

    # Warme Weihnachtsmarkt-Laternen entlang des Engpasses
    for lx, ly in ((-5.5, 11.0), (5.5, 11.0), (0.0, 19.0), (-5.5, 27.0), (5.5, 27.0)):
        ld = bpy.data.lights.new(name=f"Lamp_{lx}_{ly}", type="POINT")
        ld.energy = 2200.0
        ld.color = (1.0, 0.80, 0.52)
        ld.shadow_soft_size = 0.6
        lobj = bpy.data.objects.new(name=f"Lamp_{lx}_{ly}", object_data=ld)
        bpy.context.collection.objects.link(lobj)
        lobj.location = (lx, ly, 6.2)


def _build_person_templates():
    """Erstellt EINMALIG 2 Basis-Meshes (Zylinder & Kugel) — Instanziierung aller 185 Personen dauert < 0.1 s!"""
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.5, depth=1.0, location=(0, 0, -50))
    cyl_obj = bpy.context.active_object
    cyl_mesh = cyl_obj.data
    bpy.data.objects.remove(cyl_obj, do_unlink=True)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.5, location=(0, 0, -50))
    sph_obj = bpy.context.active_object
    sph_mesh = sph_obj.data
    bpy.data.objects.remove(sph_obj, do_unlink=True)
    return cyl_mesh, sph_mesh


def _create_person_rig(pid: int, cyl_mesh, sph_mesh, coat_mat, pants_mat, skin_mat, hair_mat):
    """Erstellt eine sauber proportionierte 3D-Person (1.72 m) ohne langsame `bpy.ops`-Aufrufe."""
    col = bpy.context.collection
    root = bpy.data.objects.new(f"P_{pid}", None)
    col.objects.link(root)

    def _inst(base_mesh, name, loc, scale, mat):
        me = base_mesh.copy()
        me.materials.clear()
        me.materials.append(mat)
        o = bpy.data.objects.new(f"P_{pid}_{name}", me)
        o.location = loc
        o.scale = scale
        o.parent = root
        col.objects.link(o)
        return o

    leg_l = _inst(cyl_mesh, "legL", (-0.10, 0.0, 0.42), (0.14, 0.14, 0.84), pants_mat)
    leg_r = _inst(cyl_mesh, "legR", (0.10, 0.0, 0.42), (0.14, 0.14, 0.84), pants_mat)
    _inst(cyl_mesh, "torso", (0.0, 0.0, 1.12), (0.40, 0.25, 0.62), coat_mat)
    _inst(cyl_mesh, "armL", (-0.24, 0.0, 1.10), (0.11, 0.11, 0.54), coat_mat)
    _inst(cyl_mesh, "armR", (0.24, 0.0, 1.10), (0.11, 0.11, 0.54), coat_mat)
    _inst(sph_mesh, "head", (0.0, 0.0, 1.58), (0.21, 0.23, 0.25), skin_mat)
    _inst(sph_mesh, "hair", (0.0, -0.01, 1.63), (0.22, 0.24, 0.18), hair_mat)
    return root, leg_l, leg_r


def _setup_camera(pose: dict, width: int, height: int):
    cam_data = bpy.data.cameras.new("SimCam")
    cam_obj = bpy.data.objects.new("SimCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    e, n, z = pose["enu_m"]
    cam_obj.location = (e, n, z)
    # In Blender blickt eine Kamera standardmäßig entlang -Z; X=90° blickt nach +Y (= Nord), pitch<0 kippt nach unten!
    pitch = float(pose.get("pitch_deg", -32.0))
    yaw = float(pose.get("yaw_deg", 0.0))
    cam_obj.rotation_euler = Euler((math.radians(90.0 + pitch), 0.0, math.radians(-yaw)), "XYZ")

    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(float(pose.get("fov_h_deg", 72.0)))
    cam_data.clip_start = 0.5
    cam_data.clip_end = 300.0

    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # EEVEE Next (Blender 4.5) für schnelles, schattiertes 3D-Rendering
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except Exception:
            continue
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 16
    return cam_obj


def _create_vehicle_rig(cyl_mesh, cube_mesh, name: str = "SimVehicle", kind: str = "car", body_rgba=(0.14, 0.16, 0.22, 1.0)):
    """Erstellt ein erkennbares 3D-Fahrzeug (`car`, `van`, `truck`, `emergency`) mit Rädern, Scheiben & Lichtern."""
    col = bpy.context.collection
    root = bpy.data.objects.new(name, None)
    col.objects.link(root)

    mat_body = _make_mat(f"{name}_Body", body_rgba, roughness=0.32, metallic=0.55)
    mat_cargo = _make_mat(f"{name}_Cargo", (0.86, 0.87, 0.89, 1.0), roughness=0.45, metallic=0.15)
    mat_glass = _make_mat(f"{name}_Glass", (0.04, 0.06, 0.09, 1.0), roughness=0.12, metallic=0.2)
    mat_wheel = _make_mat(f"{name}_Wheel", (0.04, 0.04, 0.04, 1.0), roughness=0.9)
    mat_light = _make_mat(f"{name}_HL", (1.0, 0.96, 0.85, 1.0), roughness=0.2, emission=(1.0, 0.96, 0.82, 1.0), emission_strength=12.0)
    mat_tail = _make_mat(f"{name}_TL", (0.95, 0.08, 0.06, 1.0), roughness=0.2, emission=(1.0, 0.08, 0.05, 1.0), emission_strength=8.0)
    mat_blue = _make_mat(f"{name}_Blue", (0.12, 0.45, 1.0, 1.0), roughness=0.15, emission=(0.15, 0.55, 1.0, 1.0), emission_strength=18.0)

    def _part(base, pname, loc, scale, mat, rot=(0.0, 0.0, 0.0)):
        me = base.copy()
        me.materials.clear()
        me.materials.append(mat)
        o = bpy.data.objects.new(f"{name}_{pname}", me)
        o.location = loc
        o.scale = scale
        o.rotation_euler = rot
        o.parent = root
        col.objects.link(o)
        return o

    if kind == "van":
        # Weißer Liefer-Transporter (Sprinter-Silhouette)
        _part(cube_mesh, "chassis", (0.0, 0.0, 0.72), (2.05, 5.4, 0.92), mat_body)
        _part(cube_mesh, "box", (0.0, -0.45, 1.65), (1.98, 4.1, 1.28), mat_body)
        _part(cube_mesh, "windshield", (0.0, 1.85, 1.55), (1.80, 0.12, 0.75), mat_glass, rot=(math.radians(-20), 0.0, 0.0))
        _part(cube_mesh, "hl_l", (-0.72, 2.71, 0.78), (0.36, 0.08, 0.24), mat_light)
        _part(cube_mesh, "hl_r", (0.72, 2.71, 0.78), (0.36, 0.08, 0.24), mat_light)
        _part(cube_mesh, "tl_l", (-0.78, -2.71, 0.85), (0.28, 0.08, 0.36), mat_tail)
        _part(cube_mesh, "tl_r", (0.78, -2.71, 0.85), (0.28, 0.08, 0.36), mat_tail)
        wy_list, wx_val = (-1.65, 1.65), 1.02
    elif kind == "truck":
        # Versorgungs-LKW mit Kofferaufbau
        _part(cube_mesh, "cab", (0.0, 2.15, 1.35), (2.25, 1.95, 1.85), mat_body)
        _part(cube_mesh, "windshield", (0.0, 3.13, 1.65), (2.05, 0.10, 0.85), mat_glass)
        _part(cube_mesh, "cargo", (0.0, -0.95, 1.90), (2.40, 4.40, 2.35), mat_cargo)
        _part(cube_mesh, "hl_l", (-0.82, 3.15, 0.75), (0.38, 0.08, 0.24), mat_light)
        _part(cube_mesh, "hl_r", (0.82, 3.15, 0.75), (0.38, 0.08, 0.24), mat_light)
        wy_list, wx_val = (-2.0, 1.95), 1.15
    else:
        # PKW / SUV / Einsatzfahrzeug
        _part(cube_mesh, "chassis", (0.0, 0.0, 0.65), (1.95, 4.5, 0.82), mat_body)
        _part(cube_mesh, "cabin", (0.0, -0.25, 1.32), (1.72, 2.35, 0.68), mat_body)
        _part(cube_mesh, "windshield", (0.0, 0.92, 1.30), (1.62, 0.12, 0.56), mat_glass, rot=(math.radians(-22), 0.0, 0.0))
        _part(cube_mesh, "hl_l", (-0.68, 2.26, 0.72), (0.34, 0.08, 0.22), mat_light)
        _part(cube_mesh, "hl_r", (0.68, 2.26, 0.72), (0.34, 0.08, 0.22), mat_light)
        _part(cube_mesh, "tl_l", (-0.68, -2.26, 0.74), (0.34, 0.08, 0.20), mat_tail)
        _part(cube_mesh, "tl_r", (0.68, -2.26, 0.74), (0.34, 0.08, 0.20), mat_tail)
        if kind == "emergency":
            _part(cube_mesh, "lightbar", (0.0, 0.0, 1.72), (1.05, 0.22, 0.14), mat_blue)
        wy_list, wx_val = (-1.35, 1.35), 0.98

    for wx in (-wx_val, wx_val):
        for wy in wy_list:
            _part(cyl_mesh, f"w_{wx}_{wy}", (wx, wy, 0.38), (0.76, 0.76, 0.28), mat_wheel, rot=(0.0, math.radians(90), 0.0))

    root.hide_render = True
    return root


def main():
    args = _parse_args()
    in_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(in_path.read_text(encoding="utf-8"))

    _clear_scene()
    _build_environment(data)
    _setup_camera(data["pose"], args.width, args.height)

    # Realistische Winterkleidungs-Palette
    coat_mats = [
        _make_mat(f"Coat_{i}", col, roughness=0.82)
        for i, col in enumerate([
            (0.08, 0.12, 0.22, 1.0),
            (0.32, 0.08, 0.09, 1.0),
            (0.11, 0.20, 0.14, 1.0),
            (0.18, 0.18, 0.20, 1.0),
            (0.38, 0.26, 0.14, 1.0),
            (0.24, 0.16, 0.28, 1.0),
            (0.52, 0.48, 0.42, 1.0),
            (0.10, 0.10, 0.12, 1.0),
        ])
    ]
    pants_mats = [
        _make_mat("PantsDark", (0.07, 0.08, 0.11, 1.0), roughness=0.88),
        _make_mat("PantsJeans", (0.10, 0.16, 0.26, 1.0), roughness=0.85),
    ]
    skin_mat = _make_mat("Skin", (0.76, 0.56, 0.44, 1.0), roughness=0.65)
    hair_mats = [
        _make_mat("HairDark", (0.08, 0.06, 0.05, 1.0), roughness=0.85),
        _make_mat("HairBrown", (0.22, 0.14, 0.08, 1.0), roughness=0.82),
        _make_mat("BeanieRed", (0.45, 0.10, 0.10, 1.0), roughness=0.9),
        _make_mat("BeanieGrey", (0.30, 0.32, 0.35, 1.0), roughness=0.9),
    ]

    cyl_mesh, sph_mesh = _build_person_templates()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -50))
    cube_obj = bpy.context.active_object
    cube_mesh = cube_obj.data
    bpy.data.objects.remove(cube_obj, do_unlink=True)

    veh_root = _create_vehicle_rig(cyl_mesh, cube_mesh, name="SimVehicle", kind="car")
    frames = data.get("frames", [])
    # Mehrere benannte Fahrzeuge aus `vehicles` einmalig voranlegen
    veh_rigs = {}
    veh_specs = {}
    for fr in frames:
        for v in fr.get("vehicles", []):
            vid = str(v["id"])
            if vid not in veh_specs:
                veh_specs[vid] = (str(v.get("kind", "car")), tuple(v.get("rgba", (0.14, 0.16, 0.22, 1.0))))
    for vid, (vkind, vrgba) in veh_specs.items():
        veh_rigs[vid] = _create_vehicle_rig(cyl_mesh, cube_mesh, name=f"Veh_{vid}", kind=vkind, body_rgba=vrgba)

    all_ids = sorted({int(a["id"]) for fr in frames for a in fr.get("agents", [])})
    rigs = {}
    for idx, aid in enumerate(all_ids):
        rigs[aid] = _create_person_rig(
            aid,
            cyl_mesh,
            sph_mesh,
            coat_mats[idx % len(coat_mats)],
            pants_mats[idx % len(pants_mats)],
            skin_mat,
            hair_mats[idx % len(hair_mats)],
        )

    scene = bpy.context.scene
    for fi, fr in enumerate(frames):
        present = set()
        t_s = float(fr.get("sim_time_s", fi * 0.2))
        for a in fr.get("agents", []):
            aid = int(a["id"])
            present.add(aid)
            root, leg_l, leg_r = rigs[aid]
            root.hide_render = False
            if a.get("lying"):
                # Liegende Person (medizinischer Notfall für M3 Pose!)
                root.location = (float(a["e"]), float(a["n"]), 0.16)
                root.rotation_euler = (math.radians(90.0), 0.0, math.radians(float(a.get("yaw_deg", 35.0))))
                leg_l.rotation_euler = (0.05, 0.0, 0.0)
                leg_r.rotation_euler = (-0.05, 0.0, 0.0)
            else:
                root.location = (float(a["e"]), float(a["n"]), 0.0)
                vx, vy = float(a.get("vx", 0.0)), float(a.get("vy", 0.0))
                spd = math.hypot(vx, vy)
                if spd > 0.1:
                    # Blender-Ausrichtung: +Y = Nord -> atan2(-vx, vy)
                    root.rotation_euler = (0.0, 0.0, math.atan2(-vx, vy))
                    swing = 0.28 * math.sin(t_s * 6.5 + aid)
                else:
                    swing = 0.0
                leg_l.rotation_euler = (swing, 0.0, 0.0)
                leg_r.rotation_euler = (-swing, 0.0, 0.0)

        for aid, (root, _, _) in rigs.items():
            if aid not in present:
                root.hide_render = True

        veh = fr.get("vehicle")
        if veh:
            veh_root.hide_render = False
            veh_root.location = (float(veh["e"]), float(veh["n"]), 0.0)
            veh_root.rotation_euler = (0.0, 0.0, math.radians(float(veh.get("yaw_deg", 0.0))))
        else:
            veh_root.hide_render = True

        seen_v = set()
        for v in fr.get("vehicles", []):
            vid = str(v["id"])
            seen_v.add(vid)
            vr = veh_rigs[vid]
            vr.hide_render = False
            vr.location = (float(v["e"]), float(v["n"]), 0.0)
            vr.rotation_euler = (0.0, 0.0, math.radians(float(v.get("yaw_deg", 0.0))))
        for vid, vr in veh_rigs.items():
            if vid not in seen_v:
                vr.hide_render = True

        scene.render.filepath = str(out_dir / f"frame_{fi:04d}.png")
        bpy.ops.render.render(write_still=True)

    print(f"BLENDER_RENDER_DONE: {len(frames)} frames -> {out_dir}")


if __name__ == "__main__":
    main()
