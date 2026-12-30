"""Runs inside the Unreal editor: photographs the level through its cameras once shaders are ready, then quits.

Environment: SHOT = png to write, SHOT_MAP = level, SHOT_VIEWS = optional json list of [name, [x, y, z] metres in Blender axes, yaw, pitch, lens mm].
"""

import json
import math
import os
import time

import unreal

OUT, WAIT = os.environ["SHOT"], float(os.environ.get("SHOT_WAIT", "25"))
state = dict(step=0, since=time.time(), task=None, queue=None, start=time.time())
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(os.environ["SHOT_MAP"])
for name, value in (("r.Editor.Viewport.ScreenPercentageMode.RealTime", 0), ("r.Editor.Viewport.ScreenPercentage", 100), ("r.ScreenPercentage", 100)):  # unseen editors render at a lower size
    was = unreal.SystemLibrary.get_console_variable_float_value(name)
    unreal.SystemLibrary.execute_console_command(None, f"{name} {value}")
    unreal.log_warning(f"SHOT {name} {was} -> {unreal.SystemLibrary.get_console_variable_float_value(name)}")


def cameras():
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    cam = [a for a in actors.get_all_level_actors() if a.get_actor_label() == "PhotoCamera"][0]
    comp = cam.get_cine_camera_component()
    yield OUT, cam
    for name, (x, y, z), yaw, pitch, lens in json.loads(os.environ.get("SHOT_VIEWS", "[]")):
        cam.set_actor_location_and_rotation(unreal.Vector(x * 100, -y * 100, z * 100), unreal.Rotator(0, math.degrees(pitch), math.degrees(yaw) - 90), False, False)
        comp.set_editor_property("current_focal_length", lens)
        yield OUT.replace(".png", f"_{name}.png"), cam


def tick(delta):
    try:
        step()
    except Exception as err:  # never leave an unseen editor running
        unreal.log_warning(f"SHOT failed: {err!r}")
        unreal.unregister_slate_post_tick_callback(handle)
        unreal.SystemLibrary.quit_editor()


def step():
    s = state
    if time.time() - s["start"] > 1500:
        unreal.log_warning("SHOT gave up")
        unreal.SystemLibrary.quit_editor()
        return
    if s["step"] == 0:
        s["queue"], s["step"] = cameras(), 1
    if s["step"] == 1:
        try:
            s["file"], cam = next(s["queue"])
        except StopIteration:
            unreal.log_warning("SHOT done")
            unreal.unregister_slate_post_tick_callback(handle)
            unreal.SystemLibrary.quit_editor()
            return
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(cam)
        s.update(step=2, since=time.time(), cam=cam)
    elif s["step"] == 2 and time.time() - s["since"] > WAIT:  # light and reflections settle over many frames
        s["task"] = unreal.AutomationLibrary.take_high_res_screenshot(1600, 1191, s["file"], s["cam"])
        s["step"] = 3
    elif s["step"] == 3 and s["task"].is_task_done():
        unreal.log_warning(f"SHOT {s['file']} {os.path.exists(s['file'])}")
        s["step"] = 1


handle = unreal.register_slate_post_tick_callback(tick)
