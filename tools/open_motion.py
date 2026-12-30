"""Blender 안에서 실행된다. BVH를 불러와 앞에서 보이게 하고 재생한다."""
import sys

import bpy
from mathutils import Quaternion, Vector

path = sys.argv[sys.argv.index("--") + 1]
for name in ("Cube", "Light", "Camera"):        # Blender가 기본으로 띄우는 물체는 치운다
    if name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[name])
bpy.ops.import_anim.bvh(filepath=path, update_scene_fps=True, update_scene_duration=True)
rig = bpy.context.object
rig.show_in_front = True
bpy.context.scene.frame_end = int(rig.animation_data.action.frame_range[1])   # 짧은 녹화도 끝에서 반복
print(f"불러옴: 뼈 {len(rig.data.bones)}개, {bpy.context.scene.frame_end}프레임, "
      f"초당 {bpy.context.scene.render.fps}프레임", flush=True)


def play():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active.region_3d
                view.view_perspective = "PERSP"
                view.view_rotation = Quaternion((0.7604, 0.6494, 0, 0))   # 앞에서 살짝 위
                view.view_location = Vector((0, 0, 0.9))
                view.view_distance = 5
        with bpy.context.temp_override(window=window, screen=window.screen):
            if not window.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
        return


if not bpy.app.background:
    bpy.app.timers.register(play, first_interval=0.5)
