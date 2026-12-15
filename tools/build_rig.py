#!/usr/bin/env python3
"""Build the rigged scene (operator + AK-74M + armature) and save it as rigged.blend.

Run with Blender's Python (bpy):
    LD_LIBRARY_PATH=/tmp/xstubs/lib /tmp/bpyenv/bin/python tools/build_rig.py

Inputs : assets/SWATOWEC_small.glb, assets/ak-74m_small.glb
Output : work/rigged.blend
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rig_def  # noqa: E402

ASSETS = os.path.join(ROOT, "assets")
WORK = os.path.join(ROOT, "work")
os.makedirs(WORK, exist_ok=True)


def log(*a):
    print("[build_rig]", *a, flush=True)


# ---------------------------------------------------------------------------------------
# 1. Operator mesh
# ---------------------------------------------------------------------------------------
def import_operator():
    """Import operator GLB; returns (body_obj, head_obj).

    The source model has three meshes: Body (clothes/gloves/boots), HeadGear (helmet,
    mask, NVG, headset) and Eyelashes. We keep the HeadGear as a separate object so
    first-person renders/viewers can hide the head, the rest is joined into body.
    """
    bpy.ops.import_scene.gltf(filepath=os.path.join(ASSETS, "SWATOWEC_small.glb"))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    log("operator meshes:", [o.name for o in meshes])
    for o in meshes:
        mw = o.matrix_world.copy()
        o.data.transform(Matrix.Translation((0, 0, -rig_def.Z_OFFSET)) @ mw)
        o.matrix_world = Matrix.Identity(4)
        o.parent = None
    for o in list(bpy.context.scene.objects):
        if o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    head = None
    body = []
    for o in meshes:
        mats = [m.name for m in o.data.materials if m]
        if any("HeadGear" in m for m in mats):
            head = o
        else:
            body.append(o)
    assert head is not None, "HeadGear mesh not found"
    head.name = "Operator_Head"
    head.data.name = "Operator_HeadMesh"
    bpy.ops.object.select_all(action="DESELECT")
    for o in body:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body[0]
    bpy.ops.object.join()
    op = bpy.context.view_layer.objects.active
    op.name = "Operator_Body"
    op.data.name = "Operator_BodyMesh"
    log("body verts:", len(op.data.vertices), "polys:", len(op.data.polygons),
        "head verts:", len(head.data.vertices), "polys:", len(head.data.polygons))
    return op, head


# ---------------------------------------------------------------------------------------
# 2. Weapon mesh
# ---------------------------------------------------------------------------------------
GUN_PARTS_MAIN = [
    "Stock_low_0", "Stock_plate_low_1", "Sling_mount_low_2", "Receiver_low_3", "Grip_low_4",
    "Rivets_low_5", "Trigger_guard_low_7", "Rear_Sight_Block_low_10", "Rear_Sight_Block_Lever_low_11",
    "Reciever_low_12", "Dust_cover_inside_low_13", "Handguard_low_14", "Handguard_up_low_15",
    "Barrel_low_17", "Gas_block_low_18", "Button_low_19", "Cleaning_rod_low_20", "Dust_cover_low_21",
    "Rear_Sight_Knobs_low_23", "Rear_Sight_Leaf_low_24", "Dovetail_low_25", "Button2_low_26",
]


def import_weapon():
    """Import the AK, bake part transforms, convert to gun-local metres, rest-pose them."""
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(ASSETS, "ak-74m_small.glb"))
    bpy.context.view_layer.update()
    scene_objs = [o for o in bpy.context.scene.objects if o not in before]
    log("gun objects:", len(scene_objs))
    W = rig_def.weapon_rest_matrix()
    origin = Vector(rig_def.GUN_ORIGIN)
    scale = rig_def.GUN_SCALE
    # blender import coords -> gun-local metres -> rest pose (armature space)
    M_gl = Matrix.Scale(scale, 4) @ Matrix.Translation(-origin)
    part_meshes = {}
    for o in scene_objs:
        if o.type != "MESH":
            continue
        pname = o.parent.name if o.parent else o.name
        mw = o.matrix_world.copy()
        # detach BEFORE transforming data: the mesh data is authored in local space
        o.parent = None
        o.matrix_world = Matrix.Identity(4)
        o.data.transform(W @ M_gl @ mw)
        part_meshes[pname] = o
    for o in scene_objs:
        if o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    return part_meshes


def join_gun(part_meshes):
    """Join gun parts into 'AK74M' with vertex groups per moving part + 'AK_FreshMag' copy."""
    # Ensure a single shared material for all parts
    mat = None
    for o in part_meshes.values():
        if o.material_slots:
            mat = o.material_slots[0].material
            break
    for pname, o in part_meshes.items():
        if not o.material_slots or o.material_slots[0].material != mat:
            o.data.materials.clear()
            o.data.materials.append(mat)
            for p in o.data.polygons:
                p.material_index = 0
    # vertex group for the bone that drives each part
    for pname, o in part_meshes.items():
        bone = rig_def.GUN_PART_TO_BONE.get(pname, "Weapon")
        vg = o.vertex_groups.new(name=bone)
        vg.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
    # fresh-mag duplicate
    mag = part_meshes["Magazine_low_16"]
    fresh = mag.copy()
    fresh.data = mag.data.copy()
    fresh.name = "AK_FreshMag"
    fresh.data.name = "AK_FreshMagMesh"
    bpy.context.scene.collection.objects.link(fresh)
    fresh.vertex_groups.clear()
    vg = fresh.vertex_groups.new(name="Weapon_MagB")
    vg.add(list(range(len(fresh.data.vertices))), 1.0, "REPLACE")
    # join main parts
    bpy.ops.object.select_all(action="DESELECT")
    for o in part_meshes.values():
        o.select_set(True)
    bpy.context.view_layer.objects.active = part_meshes["Receiver_low_3"]
    bpy.ops.object.join()
    gun = bpy.context.view_layer.objects.active
    gun.name = "AK74M"
    gun.data.name = "AK74MMesh"
    log("gun verts:", len(gun.data.vertices), "polys:", len(gun.data.polygons),
        "groups:", [g.name for g in gun.vertex_groups])
    return gun, fresh


# ---------------------------------------------------------------------------------------
# 3. Armature
# ---------------------------------------------------------------------------------------
def build_armature():
    arm_data = bpy.data.armatures.new("OperatorRig")
    arm = bpy.data.objects.new("OperatorRig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = {}
    for spec in rig_def.build_bones():
        eb = arm_data.edit_bones.new(spec["name"])
        eb.head = spec["head"]
        eb.tail = spec["tail"]
        eb.roll = 0.0
        ebones[spec["name"]] = eb
        eb.use_deform = spec["deform"]
    for spec in rig_def.build_bones():
        if spec["parent"]:
            eb = ebones[spec["name"]]
            eb.parent = ebones[spec["parent"]]
            eb.use_connect = spec["connect"]
    # sensible rolls: limbs roll toward a consistent "up/back" reference
    for nm, eb in ebones.items():
        if nm == "Weapon":
            # make the Weapon bone axes identical to the gun-local axes (X right, Y muzzle, Z up),
            # so local_rest[child] == weapon_rest_matrix()^-1 @ rest[child] (pose_kit._gun_local_rest)
            Wr = rig_def.weapon_rot(*rig_def.GUN_REST_ANGLES)
            eb.align_roll(Vector(rig_def.mat_vec(Wr, (0, 0, 1))))
            continue
        if nm.startswith("Weapon") or nm in ("Root", "Camera_FPV"):
            continue
        eb.align_roll(Vector((0, 0, 1)) if abs((eb.tail - eb.head).normalized().z) < 0.8 else Vector((0, 1, 0)))
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_data.display_type = "OCTAHEDRAL"
    log("bones:", len(arm_data.bones))
    return arm


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = rig_def.FPS
    scene.unit_settings.system = "METRIC"

    op, head = import_operator()
    part_meshes = import_weapon()
    gun, fresh = join_gun(part_meshes)
    arm = build_armature()

    # save intermediate (weights are computed in the next script)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "rigged_base.blend"))
    log("saved rigged_base.blend")


if __name__ == "__main__":
    main()
