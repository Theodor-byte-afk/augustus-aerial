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
    mat_roof = _make_mat("RoofTile", (0.28, 0.14, 0.11, 1.0), roughness=0.75)
    mat_stall = _make_mat("StallWood", (0.24, 0.15, 0.09, 1.0), roughness=0.8)
    mat_stall_glow = _make_mat("StallWarm", (0.95, 0.72, 0.35, 1.0), roughness=0.4, emission=(1.0, 0.75, 0.35, 1.0), emission_strength=3.5)
    mat_tree = _make_mat("PineTree", (0.06, 0.19, 0.09, 1.0), roughness=0.85)
    mat_trunk = _make_mat("TreeTrunk", (0.16, 0.10, 0.06, 1.0), roughness=0.9)

    for b in data.get("static_blocks", []):
        bid, kind, e, n, z0, w, l, h, yaw = b
        if kind == "tree":
            bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=2.5, location=(e, n, 1.25))
            tr = bpy.context.active_object
            tr.data.materials.append(mat_trunk)
            bpy.ops.mesh.primitive_cone_add(radius1=w * 0.52, radius2=0.1, depth=h - 1.5, location=(e, n, 1.5 + (h - 1.5) * 0.5))
            cn = bpy.context.active_object
            cn.name = bid
            cn.data.materials.append(mat_tree)
        elif kind == "stall":
            _add_box(bid, (e, n, z0 + h * 0.5), (w, l, h), yaw, mat_stall)
            # Warmes Schaufenster-/Lichtband an der Budenfront
            _add_box(f"{bid}_glow", (e, n - l * 0.51, z0 + h * 0.55), (w * 0.82, 0.08, h * 0.38), yaw, mat_stall_glow)
            # Satteldach-Optik
            _add_box(f"{bid}_roof", (e, n, z0 + h + 0.25), (w + 0.5, l + 0.5, 0.45), yaw, mat_roof)
        else:
            _add_box(bid, (e, n, z0 + h * 0.5), (w, l, h), yaw, mat_bld)
            _add_box(f"{bid}_roof", (e, n, z0 + h + 0.6), (w + 0.4, l + 0.4, 1.2), yaw, mat_roof)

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


def _create_vehicle_rig(cyl_mesh):
    """Erstellt ein erkennbares 3D-Fahrzeug (SUV/Transporter mit Rädern, Windschutzscheibe & Scheinwerfern)."""
    col = bpy.context.collection
    root = bpy.data.objects.new("SimVehicle", None)
    col.objects.link(root)

    mat_body = _make_mat("CarBody", (0.14, 0.16, 0.22, 1.0), roughness=0.32, metallic=0.6)
    mat_glass = _make_mat("CarGlass", (0.04, 0.06, 0.09, 1.0), roughness=0.12, metallic=0.2)
    mat_wheel = _make_mat("CarWheel", (0.04, 0.04, 0.04, 1.0), roughness=0.9)
    mat_light = _make_mat("CarHeadlight", (1.0, 0.96, 0.85, 1.0), roughness=0.2, emission=(1.0, 0.96, 0.82, 1.0), emission_strength=12.0)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -50))
    cube_obj = bpy.context.active_object
    cube_mesh = cube_obj.data
    bpy.data.objects.remove(cube_obj, do_unlink=True)

    def _part(base, name, loc, scale, mat, rot=(0.0, 0.0, 0.0)):
        me = base.copy()
        me.materials.clear()
        me.materials.append(mat)
        o = bpy.data.objects.new(f"Veh_{name}", me)
        o.location = loc
        o.scale = scale
        o.rotation_euler = rot
        o.parent = root
        col.objects.link(o)
        return o

    # Karosserie + Kabine + Windschutzscheibe + 2 Scheinwerfer + 4 Räder
    _part(cube_mesh, "chassis", (0.0, 0.0, 0.65), (1.95, 4.5, 0.82), mat_body)
    _part(cube_mesh, "cabin", (0.0, -0.25, 1.32), (1.72, 2.35, 0.68), mat_body)
    _part(cube_mesh, "windshield", (0.0, 0.92, 1.30), (1.62, 0.12, 0.56), mat_glass, rot=(math.radians(-22), 0.0, 0.0))
    _part(cube_mesh, "hl_l", (-0.68, 2.26, 0.72), (0.34, 0.08, 0.22), mat_light)
    _part(cube_mesh, "hl_r", (0.68, 2.26, 0.72), (0.34, 0.08, 0.22), mat_light)
    for wx in (-0.98, 0.98):
        for wy in (-1.35, 1.35):
            _part(cyl_mesh, f"w_{wx}_{wy}", (wx, wy, 0.36), (0.72, 0.72, 0.26), mat_wheel, rot=(0.0, math.radians(90), 0.0))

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
    veh_root = _create_vehicle_rig(cyl_mesh)
    frames = data.get("frames", [])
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

        scene.render.filepath = str(out_dir / f"frame_{fi:04d}.png")
        bpy.ops.render.render(write_still=True)

    print(f"BLENDER_RENDER_DONE: {len(frames)} frames -> {out_dir}")


if __name__ == "__main__":
    main()
