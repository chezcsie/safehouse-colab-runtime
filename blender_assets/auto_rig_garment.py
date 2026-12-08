# -*- coding: utf-8 -*-
"""
Safehouse 3D 服飾自動對齊、減面、綁骨與雙軌 GLB 匯出腳本（無頭 Blender 4.5.9）。

設計給 Google Colab GPU 推論後（Hunyuan3D-2mv / TRELLIS.2）及本機煙霧測試使用：
1. 匯入原始 AI 生成之 .glb 網格，過濾骨架佔位輔助物件並合併為主服飾網格。
2. 載入標準男性素體 avatar_base.blend（含未分割參考素體 + 53 根骨架 + 9 大部位頂點群組 + 3 組 Morph Targets），
   若僅提供 --avatar-glb 則自動組合還原 9 大部位參考素體。
3. 依據 category（inner|mid|outer|bottom|shoes|accessory）進行比例與地標對齊，
   並沿法線施加分層防穿模外推間隙（inner +4mm、mid +9mm、outer +16mm、bottom +5mm、shoes +3mm）。
4. 若三角面數超過 40,000，以保留 UV 之 COLLAPSE 模式減面至 25,000 ~ 40,000（預設 32,000）；
   並將內嵌貼圖縮放至最大 1024x1024。
5. 透過 Blender DATA_TRANSFER（VGROUP_WEIGHTS, POLYINTERP_NEAREST）轉移 53 根骨骼權重，
   掛載 Armature 修改器，並以 BVH 重心插值轉移 body_weight、shoulder_width、muscle_tone Morph Targets。
6. 動態計算 9 大身體部位覆蓋率並套用安全遮罩規則產出 hideBodyParts，寫入 glTF extras，
   分別匯出 standalone_garment.glb、rigged_garment.glb（禁用 Draco 壓縮）與 meta.json。
"""

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_AVATAR_BLEND = os.path.join(SCRIPT_DIR, "avatar_base.blend")

VALID_CATEGORIES = ("inner", "mid", "outer", "bottom", "shoes", "accessory")

# 各服飾層級法線外推防穿模安全間隙（公尺）
LAYER_CLEARANCE_M = {
    "inner": 0.004,
    "mid": 0.009,
    "outer": 0.016,
    "bottom": 0.005,
    "shoes": 0.003,
    "accessory": 0.004,
}

BODY_PARTS = (
    "body_head",
    "body_torso",
    "body_upper_arms",
    "body_forearms",
    "body_hands",
    "body_pelvis",
    "body_thighs",
    "body_calves",
    "body_feet",
)

MORPH_NAMES = ("body_weight", "shoulder_width", "muscle_tone")


def parse_args():
    """解析 '--' 後的命令列參數。"""
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Safehouse 服飾自動對齊與綁骨工具")
    parser.add_argument("--input-glb", required=True, help="原始 AI 生成或測試用之輸入 .glb 路徑")
    parser.add_argument("--avatar-blend", default="", help="標準素體 avatar_base.blend 路徑（未指定時預設同目錄 avatar_base.blend）")
    parser.add_argument("--avatar-glb", default="", help="備援用 avatar_base.glb 路徑（未提供 .blend 時使用）")
    parser.add_argument("--category", required=True, choices=VALID_CATEGORIES, help="服飾穿戴層級分類")
    parser.add_argument("--out-rigged-glb", required=True, help="輸出已綁骨試穿用 rigged_garment.glb 路徑")
    parser.add_argument("--out-standalone-glb", required=True, help="輸出單品展示用 standalone_garment.glb 路徑")
    parser.add_argument("--out-meta-json", required=True, help="輸出中繼資料 meta.json 路徑")
    parser.add_argument("--target-tris", type=int, default=32000, help="目標三角面數（超過 40,000 時減面至此數值）")
    parser.add_argument("--texture-size", type=int, default=1024, help="貼圖最大邊長像素（預設 1024）")
    parser.add_argument("--backend", default="", help="選填：生成後端名稱（hunyuan3d_2mv 或 trellis_2）")
    return parser.parse_args(argv)


def clear_scene():
    """重置 Blender 場景為空白狀態。"""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def deselect_all():
    """切回物件模式並取消全部選取。"""
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")


def count_tris(mesh_obj):
    """計算網格三角化後的總三角形面數。"""
    return int(sum(max(1, len(p.vertices) - 2) for p in mesh_obj.data.polygons))


def get_world_bounds(obj):
    """取得物件在世界座標系下的最小、最大點與尺寸。"""
    mw = obj.matrix_world
    pts = np.array([(mw @ v.co)[:] for v in obj.data.vertices], dtype=np.float64)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return mn, mx, 0.5 * (mn + mx), mx - mn


def import_raw_garment(input_glb):
    """匯入輸入 GLB，過濾骨形佔位輔助網格並合併成單一服飾物件。"""
    if not os.path.isfile(input_glb):
        raise FileNotFoundError(f"找不到輸入 GLB 檔案：{input_glb}")

    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=input_glb)
    imported_objs = [o for o in bpy.data.objects if o not in before_objs]

    # 收集被骨架引用為 custom_shape 的佔位網格
    bone_shapes = set()
    imported_rigs = [o for o in imported_objs if o.type == "ARMATURE"]
    for rig_obj in imported_rigs:
        for pb in rig_obj.pose.bones:
            if pb.custom_shape is not None:
                bone_shapes.add(pb.custom_shape)

    mesh_candidates = [o for o in imported_objs if o.type == "MESH" and o not in bone_shapes]

    # 過濾 glTF 匯入器對綁骨自動生成的 Icosphere 骨形網格
    garment_meshes = []
    non_ico = [
        o for o in mesh_candidates
        if not (o.name.lower().startswith("icosphere") and len(o.data.vertices) <= 120 and len(o.data.materials) == 0)
    ]
    garment_meshes = non_ico if non_ico else mesh_candidates

    # 移除不屬於服飾本體的匯入骨架與輔助物件
    keep_set = set(garment_meshes)
    for o in imported_objs:
        if o not in keep_set:
            bpy.data.objects.remove(o, do_unlink=True)

    if not garment_meshes:
        raise RuntimeError(f"輸入 GLB 中找不到有效的服飾網格：{input_glb}")

    # 清除既有父子關係、修改器與舊形態鍵，並套用世界變換
    for o in garment_meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        for mod in list(o.modifiers):
            o.modifiers.remove(mod)
        if o.data.shape_keys:
            for kb in list(o.data.shape_keys.key_blocks)[::-1]:
                o.shape_key_remove(kb)
        o.vertex_groups.clear()
        o.data.transform(o.matrix_world)
        o.matrix_world.identity()

    if len(garment_meshes) > 1:
        deselect_all()
        for o in garment_meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = garment_meshes[0]
        bpy.ops.object.join()
        garment = bpy.context.view_layer.objects.active
    else:
        garment = garment_meshes[0]

    garment.name = "SafehouseGarment"
    garment.data.name = "SafehouseGarment_mesh"
    if len(garment.data.vertices) == 0 or len(garment.data.polygons) == 0:
        raise RuntimeError("匯入的服飾網格頂點或面數為 0，無法處理。")

    return garment


def load_avatar_reference(avatar_blend, avatar_glb):
    """載入標準男性參考素體（AvatarBase）與 53 根骨架（Armature）。"""
    col = bpy.context.collection
    avatar_ref = None
    rig = None

    if not avatar_blend and not avatar_glb and os.path.isfile(DEFAULT_AVATAR_BLEND):
        avatar_blend = DEFAULT_AVATAR_BLEND

    if avatar_blend and os.path.isfile(avatar_blend):
        before = set(bpy.data.objects)
        with bpy.data.libraries.load(avatar_blend, link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                if obj.name not in col.objects:
                    col.objects.link(obj)
                if obj.type == "ARMATURE" and rig is None:
                    rig = obj
                elif obj.type == "MESH" and avatar_ref is None:
                    avatar_ref = obj
        for obj in set(bpy.data.objects) - before:
            if obj not in (avatar_ref, rig):
                bpy.data.objects.remove(obj, do_unlink=True)
    elif avatar_glb and os.path.isfile(avatar_glb):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=avatar_glb)
        loaded = [o for o in bpy.data.objects if o not in before]
        part_objs = []
        for o in loaded:
            if o.type == "ARMATURE":
                rig = o
            elif o.type == "MESH" and o.name.startswith("body_"):
                part_objs.append(o)
            else:
                bpy.data.objects.remove(o, do_unlink=True)
        if not part_objs:
            raise RuntimeError(f"avatar_glb 中找不到 body_* 子網格：{avatar_glb}")

        # 記錄各子網格所屬部位，合併成完整參考素體以供 DATA_TRANSFER
        for po in part_objs:
            vg = po.vertex_groups.get(po.name) or po.vertex_groups.new(name=po.name)
            vg.add(list(range(len(po.data.vertices))), 1.0, "REPLACE")
            po.data.transform(po.matrix_world)
            po.matrix_world.identity()
        deselect_all()
        for po in part_objs:
            po.select_set(True)
        bpy.context.view_layer.objects.active = part_objs[0]
        bpy.ops.object.join()
        avatar_ref = bpy.context.view_layer.objects.active
        avatar_ref.name = "AvatarBase"
    else:
        raise FileNotFoundError("必須提供有效的 --avatar-blend 或 --avatar-glb 路徑。")

    if avatar_ref is None or rig is None:
        raise RuntimeError("素體載入失敗：缺少 AvatarBase 網格或 53 根骨架物件。")

    # 確保參考素體變換套用完成且不干擾後續匯出選取
    if avatar_ref.matrix_world != Matrix.Identity(4):
        avatar_ref.data.transform(avatar_ref.matrix_world)
        avatar_ref.matrix_world.identity()

    return avatar_ref, rig


def extract_avatar_landmarks(avatar_ref, rig):
    """從參考素體與骨架萃取各部位世界邊界盒與關鍵高度地標。"""
    part_bounds = {}
    for pname in BODY_PARTS:
        vg = avatar_ref.vertex_groups.get(pname)
        if vg is None:
            continue
        pts = np.array(
            [
                (avatar_ref.matrix_world @ v.co)[:]
                for v in avatar_ref.data.vertices
                if any(g.group == vg.index and g.weight > 0.5 for g in v.groups)
            ],
            dtype=np.float64,
        )
        if len(pts) > 0:
            part_bounds[pname] = (pts.min(axis=0), pts.max(axis=0))

    av_mn, av_mx, av_c, av_sz = get_world_bounds(avatar_ref)
    mw_rig = rig.matrix_world

    def bone_z(bname, fallback):
        b = rig.data.bones.get(bname)
        return float((mw_rig @ b.head_local).z) if b else fallback

    def bone_pos(bname):
        b = rig.data.bones.get(bname)
        return (mw_rig @ b.head_local) if b else Vector((0.0, 0.0, 0.0))

    return {
        "world_min": av_mn,
        "world_max": av_mx,
        "part_bounds": part_bounds,
        "feet_z": float(av_mn[2]),
        "ankle_z": bone_z("foot_l", 0.072),
        "knee_z": bone_z("calf_l", 0.504),
        "pelvis_z": bone_z("pelvis", 0.923),
        "waist_z": bone_z("spine_02", 1.080),
        "chest_z": bone_z("spine_03", 1.140),
        "shoulder_z": bone_z("upperarm_l", 1.379),
        "neck_z": bone_z("neck_01", 1.482),
        "head_top_z": float(av_mx[2]),
        "wrist_l": bone_pos("hand_l"),
        "wrist_r": bone_pos("hand_r"),
    }


def category_target_box(category, landmarks, g_size):
    """依據服飾分類與素體地標計算目標空間包圍盒 (target_min, target_max)。"""
    pb = landmarks["part_bounds"]
    torso_mn, torso_mx = pb.get("body_torso", (np.array([-0.19, -0.15, 0.95]), np.array([0.19, 0.09, 1.49])))
    pelvis_mn, pelvis_mx = pb.get("body_pelvis", (np.array([-0.16, -0.13, 0.81]), np.array([0.16, 0.10, 1.01])))
    arms_mn, arms_mx = pb.get("body_forearms", (np.array([-0.51, -0.23, 1.03]), np.array([0.51, 0.02, 1.23])))
    feet_mn, feet_mx = pb.get("body_feet", (np.array([-0.25, -0.21, 0.0]), np.array([0.25, 0.05, 0.10])))
    head_mn, head_mx = pb.get("body_head", (np.array([-0.09, -0.17, 1.45]), np.array([0.09, 0.05, 1.73])))

    if category in ("inner", "mid", "outer"):
        pad_z_low = {"inner": 0.03, "mid": 0.06, "outer": 0.13}[category]
        pad_z_top = {"inner": 0.01, "mid": 0.03, "outer": 0.04}[category]
        z_min = landmarks["pelvis_z"] - pad_z_low
        z_max = landmarks["neck_z"] + pad_z_top
        # 若橫向寬度顯著寬於軀幹（含袖子），對齊袖寬；若為無袖背心則對齊肩軀寬
        has_sleeves = (g_size[0] / max(g_size[2], 1e-4)) > 0.92
        x_half = float(arms_mx[0]) if has_sleeves else float(torso_mx[0]) + 0.03
        y_center = float(0.5 * (torso_mn[1] + torso_mx[1]))
        y_half = float(0.5 * (torso_mx[1] - torso_mn[1])) + (0.04 if has_sleeves else 0.02)
        return np.array([-x_half, y_center - y_half, z_min]), np.array([x_half, y_center + y_half, z_max])

    if category == "bottom":
        is_shorts = (g_size[2] / max(g_size[0], 1e-4)) < 1.15
        z_min = landmarks["knee_z"] - 0.02 if is_shorts else landmarks["ankle_z"] - 0.01
        z_max = landmarks["waist_z"] - 0.02
        x_half = float(max(abs(pelvis_mn[0]), abs(pelvis_mx[0]))) + 0.06
        y_center = float(0.5 * (pelvis_mn[1] + pelvis_mx[1]))
        y_half = float(0.5 * (pelvis_mx[1] - pelvis_mn[1])) + 0.03
        return np.array([-x_half, y_center - y_half, z_min]), np.array([x_half, y_center + y_half, z_max])

    if category == "shoes":
        z_min = landmarks["feet_z"]
        z_max = landmarks["ankle_z"] + 0.05
        x_half = float(max(abs(feet_mn[0]), abs(feet_mx[0]))) + 0.015
        return np.array([-x_half, float(feet_mn[1]) - 0.015, z_min]), np.array([x_half, float(feet_mx[1]) + 0.015, z_max])

    # accessory：依直立高度決定錨點在頭部或上背軀幹
    if g_size[2] < 0.25:
        y_c = float(0.5 * (head_mn[1] + head_mx[1]))
        return np.array([-0.12, y_c - 0.12, float(head_mx[2]) - 0.18]), np.array([0.12, y_c + 0.12, float(head_mx[2]) + 0.04])
    y_c = float(torso_mx[1]) + 0.08
    return np.array([-0.18, y_c - 0.10, landmarks["waist_z"]]), np.array([0.18, y_c + 0.10, landmarks["shoulder_z"] + 0.03])


def is_already_aligned(category, g_mn, g_mx, g_c, t_mn, t_mx):
    """判斷輸入網格是否已與標準素體同尺度且位於目標解剖區域內。"""
    if abs(g_c[0]) > 0.16:
        return False
    overlap_z = max(0.0, min(g_mx[2], t_mx[2]) - max(g_mn[2], t_mn[2]))
    target_h = max(t_mx[2] - t_mn[2], 1e-4)
    g_h = max(g_mx[2] - g_mn[2], 1e-4)
    if category == "shoes":
        return g_mn[2] >= -0.04 and g_mx[2] <= 0.30 and g_h <= 0.28
    return (overlap_z / target_h) >= 0.65 and 0.60 <= (g_h / target_h) <= 1.55


def normalize_align_and_clear(garment, avatar_ref, landmarks, category):
    """標準化方向與尺度並對齊素體地標，最後執行法線防穿模外推間隙。"""
    g_mn, g_mx, g_c, g_sz = get_world_bounds(garment)
    t_mn, t_mx = category_target_box(category, landmarks, g_sz)

    if not is_already_aligned(category, g_mn, g_mx, g_c, t_mn, t_mx):
        # 1. 若平躺匯入（Y 軸顯著大於 Z 軸），先行轉正為直立 Z 軸向上
        if category != "shoes" and g_sz[1] > g_sz[2] * 1.25:
            rot_mat = Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
            garment.data.transform(rot_mat)
            g_mn, g_mx, g_c, g_sz = get_world_bounds(garment)
            t_mn, t_mx = category_target_box(category, landmarks, g_sz)

        # 2. 計算受限非等向縮放（保護服飾版型比例不失真）
        t_sz = t_mx - t_mn
        t_c = 0.5 * (t_mn + t_mx)
        sz = float(t_sz[2] / max(g_sz[2], 1e-4))
        sx_raw = float(t_sz[0] / max(g_sz[0], 1e-4))
        sy_raw = float(t_sz[1] / max(g_sz[1], 1e-4))
        sx = max(sz * 0.80, min(sz * 1.22, sx_raw))
        sy = max(sz * 0.80, min(sz * 1.25, sy_raw))

        bm = bmesh.new()
        bm.from_mesh(garment.data)
        for v in bm.verts:
            p = v.co
            v.co = Vector((
                (p.x - g_c[0]) * sx + t_c[0],
                (p.y - g_c[1]) * sy + t_c[1],
                (p.z - g_mn[2]) * sz + t_mn[2],
            ))
        bm.normal_update()
        bm.to_mesh(garment.data)
        bm.free()
        garment.data.update()
        print(f"[對齊轉換] 已套用地標對齊縮放：scale=({sx:.3f}, {sy:.3f}, {sz:.3f})")
    else:
        # 已對齊模型僅微調 X 軸置中
        if abs(g_c[0]) > 0.01:
            garment.data.transform(Matrix.Translation((-float(g_c[0]), 0.0, 0.0)))
        print("[對齊檢查] 偵測到服飾已位於素體對應座標區間，保留原始版型比例。")

    # 3. 沿法線施加層級外推間隙 + BVH 防穿模頂點保護
    clearance = LAYER_CLEARANCE_M[category]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    av_bvh = BVHTree.FromObject(avatar_ref, depsgraph)

    bm = bmesh.new()
    bm.from_mesh(garment.data)
    bm.normal_update()
    pushed_clip = 0
    for v in bm.verts:
        # 基本法線外推（若已對齊模型，僅需檢查近身區並做微幅外推）
        v.co += v.normal * (clearance * 0.5)
        loc, av_n, face_idx, dist = av_bvh.find_nearest(v.co)
        if face_idx is not None and dist < clearance * 2.5:
            signed_d = (v.co - loc).dot(av_n)
            if signed_d < clearance:
                v.co = loc + av_n * clearance
                pushed_clip += 1
    bm.normal_update()
    bm.to_mesh(garment.data)
    bm.free()
    garment.data.update()
    print(f"[防穿模間隙] 層級={category}，間隙=+{clearance * 1000:.1f}mm，修正貼身/穿模頂點數={pushed_clip}")


def decimate_if_needed(garment, target_tris):
    """若三角面數超過 40,000，以保留 UV 之 COLLAPSE 模式減面至目標區間（25,000 ~ 40,000）。"""
    tri_before = count_tris(garment)
    clamped_target = max(25000, min(40000, int(target_tris)))
    if tri_before <= 40000:
        print(f"[面數檢查] 三角面數={tri_before}（<= 40,000），無需減面。")
        return tri_before

    deselect_all()
    garment.select_set(True)
    bpy.context.view_layer.objects.active = garment

    ratio = clamped_target / float(tri_before)
    mod = garment.modifiers.new(name="SafehouseDecimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(0.02, min(1.0, ratio))
    bpy.ops.object.modifier_apply(modifier=mod.name)

    tri_after = count_tris(garment)
    if tri_after > 40000:
        mod2 = garment.modifiers.new(name="SafehouseDecimateGuard", type="DECIMATE")
        mod2.decimate_type = "COLLAPSE"
        mod2.ratio = max(0.05, 38500.0 / float(tri_after))
        bpy.ops.object.modifier_apply(modifier=mod2.name)
        tri_after = count_tris(garment)

    print(f"[減面完成] {tri_before} -> {tri_after} 三角面（UV 已保留）。")
    return tri_after


def resize_embedded_textures(garment, max_size):
    """將服飾材質中所有超過 max_size（預設 1024x1024）的貼圖等比例縮小並重新打包。"""
    visited = set()
    resized = 0
    for mat in garment.data.materials:
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type != "TEX_IMAGE" or node.image is None:
                continue
            img = node.image
            if img.name in visited:
                continue
            visited.add(img.name)
            w, h = img.size[0], img.size[1]
            if w <= 0 or h <= 0:
                continue
            if w > max_size or h > max_size:
                scale = float(max_size) / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                img.scale(nw, nh)
                img.pack()
                resized += 1
                print(f"[貼圖縮放] {img.name}: {w}x{h} -> {nw}x{nh}")
            elif not img.packed_file and img.filepath:
                try:
                    img.pack()
                except Exception:
                    pass
    print(f"[貼圖檢查] 已檢查 {len(visited)} 張貼圖，縮放 {resized} 張（上限 {max_size}x{max_size}）。")


def transfer_weights_and_parent(garment, avatar_ref, rig):
    """使用 Blender DATA_TRANSFER 轉移素體 53 根骨骼權重並綁定骨架。"""
    garment.vertex_groups.clear()
    deselect_all()
    garment.select_set(True)
    bpy.context.view_layer.objects.active = garment

    dt = garment.modifiers.new(name="SafehouseWeightTransfer", type="DATA_TRANSFER")
    dt.object = avatar_ref
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.datalayout_transfer(modifier=dt.name)
    bpy.ops.object.modifier_apply(modifier=dt.name)

    # 移除 body_* 部位標籤群組，只保留 53 根實際骨骼頂點群組
    bone_names = {b.name for b in rig.data.bones}
    for vg in list(garment.vertex_groups):
        if vg.name not in bone_names:
            garment.vertex_groups.remove(vg)

    # 補救極少數總權重為 0 的孤立頂點，避免 Three.js SkinnedMesh 飛散至原點
    depsgraph = bpy.context.evaluated_depsgraph_get()
    av_bvh = BVHTree.FromObject(avatar_ref, depsgraph)
    av_vgs = {vg.index: vg.name for vg in avatar_ref.vertex_groups if vg.name in bone_names}
    g_vgs = {vg.name: vg for vg in garment.vertex_groups}

    fixed_zero = 0
    for v in garment.data.vertices:
        tot = sum(g.weight for g in v.groups if g.weight > 1e-5)
        if tot > 1e-5:
            continue
        _, _, face_idx, _ = av_bvh.find_nearest(v.co)
        if face_idx is None:
            continue
        poly = avatar_ref.data.polygons[face_idx]
        accum = {}
        for bvid in poly.vertices:
            for g in avatar_ref.data.vertices[bvid].groups:
                bname = av_vgs.get(g.group)
                if bname:
                    accum[bname] = accum.get(bname, 0.0) + g.weight
        s = sum(accum.values())
        if s > 1e-6:
            for bname, w in accum.items():
                nw = w / s
                if nw > 0.005:
                    if bname not in g_vgs:
                        g_vgs[bname] = garment.vertex_groups.new(name=bname)
                    g_vgs[bname].add([v.index], nw, "REPLACE")
            fixed_zero += 1

    # 正規化權重
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    garment.parent = rig
    garment.matrix_parent_inverse.identity()
    arm_mod = garment.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig
    arm_mod.use_vertex_groups = True
    print(f"[骨架綁定] 已轉移骨骼權重至 {len(garment.vertex_groups)} 根骨骼（補救零權重頂點={fixed_zero}）。")


def transfer_morph_targets(garment, avatar_ref):
    """透過 BVH 最近三角面重心插值，從素體轉移 body_weight、shoulder_width、muscle_tone 形態鍵。"""
    if not avatar_ref.data.shape_keys or "Basis" not in avatar_ref.data.shape_keys.key_blocks:
        raise RuntimeError("avatar_base 參考素體缺少 Basis 形態鍵，無法轉移 Morph Targets。")

    av_sk = avatar_ref.data.shape_keys.key_blocks
    basis_coords = np.array([p.co[:] for p in av_sk["Basis"].data], dtype=np.float64)

    morph_deltas = {}
    for mname in MORPH_NAMES:
        if mname not in av_sk:
            raise RuntimeError(f"avatar_base 參考素體缺少形態鍵：{mname}")
        target_coords = np.array([p.co[:] for p in av_sk[mname].data], dtype=np.float64)
        morph_deltas[mname] = target_coords - basis_coords

    depsgraph = bpy.context.evaluated_depsgraph_get()
    av_bvh = BVHTree.FromObject(avatar_ref, depsgraph)

    n_verts = len(garment.data.vertices)
    g_basis = np.array([v.co[:] for v in garment.data.vertices], dtype=np.float64)
    g_deltas = {mname: np.zeros((n_verts, 3), dtype=np.float32) for mname in MORPH_NAMES}

    for vi in range(n_verts):
        p = Vector(g_basis[vi])
        loc, _, face_idx, dist = av_bvh.find_nearest(p)
        if face_idx is None:
            continue
        poly = avatar_ref.data.polygons[face_idx]
        v_indices = list(poly.vertices)
        poly_pts = [Vector(basis_coords[idx]) for idx in v_indices]
        bary_w = poly_3d_calc(poly_pts, loc)
        # 距離過遠的垂墜配件（>12cm）漸進衰減位移，近身區 100% 同步變形
        atten = 1.0 if dist <= 0.12 else max(0.2, 1.0 - (dist - 0.12) / 0.25)

        for mname in MORPH_NAMES:
            d_mat = morph_deltas[mname]
            dv = np.zeros(3, dtype=np.float64)
            for k, idx in enumerate(v_indices):
                dv += bary_w[k] * d_mat[idx]
            g_deltas[mname][vi] = (dv * atten).astype(np.float32)

    garment.shape_key_add(name="Basis", from_mix=False)
    for mname in MORPH_NAMES:
        sk = garment.shape_key_add(name=mname, from_mix=False)
        target_pos = g_basis.astype(np.float32) + g_deltas[mname]
        sk.data.foreach_set("co", target_pos.ravel())
        sk.value = 0.0
    print("[形態轉移] 已完成 body_weight、shoulder_width、muscle_tone 形態鍵轉移。")


def compute_hide_body_parts(garment, avatar_ref, landmarks, category, input_glb):
    """依據服飾網格對 9 大素體區域的幾何覆蓋率，結合安全遮罩規則計算 hideBodyParts。"""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    g_bvh = BVHTree.FromObject(garment, depsgraph)

    # 依部位特性設定距離覆蓋門檻（公尺）
    part_dist_thresh = {
        "body_head": 0.045,
        "body_torso": 0.070,
        "body_upper_arms": 0.060,
        "body_forearms": 0.055,
        "body_hands": 0.045,
        "body_pelvis": 0.065,
        "body_thighs": 0.065,
        "body_calves": 0.060,
        "body_feet": 0.055,
    }

    coverage_ratios = {}
    for pname in BODY_PARTS:
        vg = avatar_ref.vertex_groups.get(pname)
        if vg is None:
            coverage_ratios[pname] = 0.0
            continue
        part_pts = [
            avatar_ref.matrix_world @ v.co
            for v in avatar_ref.data.vertices
            if any(g.group == vg.index and g.weight > 0.5 for g in v.groups)
        ]
        if not part_pts:
            coverage_ratios[pname] = 0.0
            continue
        thresh = part_dist_thresh[pname]
        covered = 0
        for pt in part_pts:
            _, _, face_idx, dist = g_bvh.find_nearest(pt)
            if face_idx is not None and dist <= thresh:
                covered += 1
        coverage_ratios[pname] = round(float(covered) / float(len(part_pts)), 4)

    # 檢查袖口是否確實到達手腕附近，防止短袖或七分袖誤隱藏前臂導致手腕懸空斷裂
    wrist_l = landmarks["wrist_l"]
    wrist_r = landmarks["wrist_r"]
    _, _, f_wl, dist_wl = g_bvh.find_nearest(wrist_l)
    _, _, f_wr, dist_wr = g_bvh.find_nearest(wrist_r)
    reaches_wrist = (f_wl is not None and dist_wl <= 0.085) and (f_wr is not None and dist_wr <= 0.085)

    hide_parts = []
    input_low = os.path.basename(input_glb).lower()
    is_gloves = category == "accessory" and ("glove" in input_low or "手套" in input_low)

    if category in ("inner", "mid", "outer"):
        if coverage_ratios["body_torso"] >= 0.72:
            hide_parts.append("body_torso")
        if coverage_ratios["body_upper_arms"] >= 0.55:
            hide_parts.append("body_upper_arms")
        if coverage_ratios["body_forearms"] >= 0.88 and reaches_wrist:
            hide_parts.append("body_forearms")
    elif category == "bottom":
        if coverage_ratios["body_pelvis"] >= 0.50:
            hide_parts.append("body_pelvis")
        if coverage_ratios["body_thighs"] >= 0.50:
            hide_parts.append("body_thighs")
        if coverage_ratios["body_calves"] >= 0.60:
            hide_parts.append("body_calves")
    elif category == "shoes":
        if coverage_ratios["body_feet"] >= 0.45:
            hide_parts.append("body_feet")
    elif is_gloves:
        if coverage_ratios["body_hands"] >= 0.50:
            hide_parts.append("body_hands")

    # 絕對安全規則：永不隱藏頭部；非手套絕不隱藏手掌
    hide_parts = [p for p in hide_parts if p != "body_head" and (p != "body_hands" or is_gloves)]
    print(f"[遮罩計算] 覆蓋率={coverage_ratios}")
    print(f"[遮罩結果] hideBodyParts={hide_parts} (到達手腕={reaches_wrist})")
    return hide_parts, coverage_ratios


def write_gltf_extras(obj, extras_dict):
    """將 Safehouse 中繼資料寫入物件與網格自訂屬性，供 export_extras=True 匯出至 glTF。"""
    for k, v in extras_dict.items():
        obj[k] = v
        obj.data[k] = v


def export_rigged_and_standalone(garment, rig, extras_dict, out_rigged, out_standalone):
    """分別匯出 rigged_garment.glb（含骨架與 Morph）及置中 standalone_garment.glb（無骨架）。"""
    os.makedirs(os.path.dirname(os.path.abspath(out_rigged)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_standalone)), exist_ok=True)

    # 1. 匯出試穿用 rigged_garment.glb
    write_gltf_extras(garment, extras_dict)
    deselect_all()
    rig.hide_set(False)
    rig.hide_viewport = False
    rig.select_set(True)
    garment.hide_set(False)
    garment.hide_viewport = False
    garment.select_set(True)
    bpy.context.view_layer.objects.active = rig

    bpy.ops.export_scene.gltf(
        filepath=out_rigged,
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_morph=True,
        export_yup=True,
        export_extras=True,
        export_draco_mesh_compression_enable=False,
    )
    print(f"[匯出完成] rigged_garment.glb -> {out_rigged}")

    # 2. 複製並建立單品展示用 standalone_garment.glb（置中於原點、無骨架與無 Morph）
    s_obj = garment.copy()
    s_obj.data = garment.data.copy()
    s_obj.name = "SafehouseStandaloneGarment"
    s_obj.data.name = "SafehouseStandaloneGarment_mesh"
    bpy.context.collection.objects.link(s_obj)

    s_obj.parent = None
    s_obj.matrix_world = garment.matrix_world.copy()
    for mod in list(s_obj.modifiers):
        s_obj.modifiers.remove(mod)
    if s_obj.data.shape_keys:
        for kb in list(s_obj.data.shape_keys.key_blocks)[::-1]:
            s_obj.shape_key_remove(kb)
    s_obj.vertex_groups.clear()

    # 套用世界變換並將幾何邊界盒中心對齊至世界原點 (0, 0, 0)
    s_obj.data.transform(s_obj.matrix_world)
    s_obj.matrix_world.identity()
    _, _, center, _ = get_world_bounds(s_obj)
    s_obj.data.transform(Matrix.Translation((-float(center[0]), -float(center[1]), -float(center[2]))))
    write_gltf_extras(s_obj, extras_dict)

    deselect_all()
    s_obj.hide_set(False)
    s_obj.hide_viewport = False
    s_obj.select_set(True)
    bpy.context.view_layer.objects.active = s_obj

    bpy.ops.export_scene.gltf(
        filepath=out_standalone,
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=False,
        export_morph=False,
        export_yup=True,
        export_extras=True,
        export_draco_mesh_compression_enable=False,
    )
    print(f"[匯出完成] standalone_garment.glb -> {out_standalone}")

    mesh_tmp = s_obj.data
    bpy.data.objects.remove(s_obj, do_unlink=True)
    bpy.data.meshes.remove(mesh_tmp, do_unlink=True)


def main():
    args = parse_args()
    clear_scene()

    print(f"[啟動] Safehouse 服飾自動綁骨 | 分類={args.category} | 輸入={args.input_glb}")
    garment = import_raw_garment(args.input_glb)
    avatar_ref, rig = load_avatar_reference(args.avatar_blend, args.avatar_glb)
    landmarks = extract_avatar_landmarks(avatar_ref, rig)

    normalize_align_and_clear(garment, avatar_ref, landmarks, args.category)
    poly_count = decimate_if_needed(garment, args.target_tris)
    resize_embedded_textures(garment, args.texture_size)

    transfer_weights_and_parent(garment, avatar_ref, rig)
    transfer_morph_targets(garment, avatar_ref)

    hide_parts, coverage_ratios = compute_hide_body_parts(
        garment, avatar_ref, landmarks, args.category, args.input_glb
    )

    extras_dict = {
        "hideBodyParts": hide_parts,
        "category": args.category,
        "polyCount": int(poly_count),
        "safehouseVersion": 1,
    }
    export_rigged_and_standalone(
        garment, rig, extras_dict, args.out_rigged_glb, args.out_standalone_glb
    )

    meta = {
        "safehouseVersion": 1,
        "category": args.category,
        "polyCount": int(poly_count),
        "hideBodyParts": hide_parts,
        "morphTargets": list(MORPH_NAMES),
        "rigBonesCount": len(rig.data.bones),
        "textureMaxResolution": int(args.texture_size),
        "layerClearanceMeters": LAYER_CLEARANCE_M[args.category],
        "dracoCompression": False,
        "generatorBackend": args.backend if args.backend else None,
        "coverageRatios": coverage_ratios,
        "standaloneGlbPath": os.path.abspath(args.out_standalone_glb),
        "riggedGlbPath": os.path.abspath(args.out_rigged_glb),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_meta_json)), exist_ok=True)
    with open(args.out_meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[中繼資料] 已寫入：{args.out_meta_json}")
    print("OK：Safehouse 服飾自動綁骨流程完成！")


if __name__ == "__main__":
    main()
