"""Turns a spec into Blender objects: materials by name, part builders by type, sky, lamps and camera."""

import importlib.util
import math
import random
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
V = Vector


def load(name):  # by path: importing the `blender_env` package would pull in non-Blender dependencies
    spec = importlib.util.spec_from_file_location(name, ROOT / "blender_env" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T, MT = load("structure_tools"), load("scene_materials")
ASSETS = MT.TEX.parent / "models"  # downloaded with scripts/fetch_polyhaven_textures.py
PARTS: dict = {}  # spec `type` -> function(scene, element)


def part(f):
    PARTS[f.__name__] = f
    return f


STANDARD = {  # available in every spec without being listed there; a spec may override them
    "dark_metal": dict(kind="plain", color=(0.025, 0.023, 0.022), rough=0.38, metal=0.8),
    "bolts": dict(kind="plain", color=(0.12, 0.08, 0.05), rough=0.5, metal=0.8),
    "steel": dict(kind="plain", color=(0.07, 0.064, 0.06), rough=0.4, metal=0.6, grain=(3, 0.12, 0.02)),
    "concrete": dict(kind="scan", texture="concrete_floor_02", tint=(0.6, 0.62, 0.75), tile=2.0, depth=0.012, strength=0.6),
    "bottle": dict(kind="plain", color=(0.03, 0.017, 0.008), rough=0.08),
    "leaf": dict(kind="leaf"),
    "valve_red": dict(kind="worn", color=(0.36, 0.06, 0.035)),
}
KINDS = {  # material kind -> texture builder for its settings
    "plain": lambda q: MT.grain(*q["grain"]) if "grain" in q else None,
    "leather": lambda q: MT.grain(60, 0.12, 0.004),
    "fabric": lambda q: MT.grain(110, 0.35, 0.004),
    "rock": lambda q: MT.rock_look(tuple(q["tint"]), q["tile"], q.get("cracks", True)),
    "scan": lambda q: MT.scanned(q["texture"], q["tile"], tuple(q["tint"]), q["depth"], q.get("strength", 1.0)),
    "worn": lambda q: MT.worn(tuple(q["color"]), (0.13, 0.075, 0.08)),
    "terrazzo": lambda q: MT.terrazzo,
    "leaf": lambda q: MT.leafy,
    "beach_sand": lambda q: MT.beach_sand(tuple(q["tint"]), q.get("trampled", 0.0)),
    "sea": lambda q: MT.sea(tuple(q["color"]), tuple(q["deep"]), q["foam"]),
    "pool_water": lambda q: MT.pool_water,
    "pool_tile": lambda q: MT.pool_tile(tuple(q["color"])),
    "wood": lambda q: MT.wood(tuple(q["color"]), q.get("wear", 0.0)),
    "timber": lambda q: MT.timber(q["texture"], q["tile"], tuple(q["tint"]), q.get("wear", 0.5), q.get("sideways", False), q.get("relief", 0.7), q.get("shine", 1.0)),
    "aged_paint": lambda q: MT.aged_paint(tuple(q["color"]), tuple(q["dirt"]), q.get("reach", 0.05), q.get("texture")),
    "gilding": lambda q: MT.gilding(tuple(q["color"]), tuple(q["dirt"]), q.get("reach", 0.03), q.get("metal", 1.0)),
    "alabaster": lambda q: MT.alabaster(tuple(q["color"]), q["power"]),
    "marble": lambda q: MT.marble(tuple(q["color"]), tuple(q["vein"]), q["slab"]),
    "bindings": lambda q: MT.bindings,
    "art": lambda q: MT.artwork(q["picture"], q.get("coat", 0.6), q.get("relief"), tuple(q["tint"]) if "tint" in q else None),
    "old_mirror": lambda q: MT.old_mirror,
    "velvet": lambda q: MT.velvet(tuple(q["color"])),
    "damask": lambda q: MT.damask(tuple(q["color"])),
    "clear_glass": lambda q: MT.see_through(tuple(q["color"]), q.get("frost", 0.0)),
    "pane": lambda q: MT.pane(tuple(q["color"]), q.get("frost", 0.0), q.get("ior", 1.45), q.get("milky", False)),
    "lampshade": lambda q: MT.lampshade(tuple(q["color"]), q["power"]),
    "hammered": lambda q: MT.hammered(q.get("scale", 16.0)),
    "canvas": lambda q: MT.canvas(tuple(q["color"])),
    "boards": lambda q: MT.boards(tuple(q["color"]), q.get("fade", 0.6)),
    "blades": lambda q: MT.blades(tuple(q["color"])),
    "straw": lambda q: MT.straw(tuple(q["color"])),
    "scrub": lambda q: MT.scrub(tuple(q["color"])),
}
ROUGH = {"leather": 0.4, "fabric": 0.9, "rock": 0.9, "terrazzo": 0.2, "leaf": 0.36, "wood": 0.6, "straw": 0.95, "canvas": 0.9, "boards": 0.8, "blades": 0.5, "scrub": 0.95, "pool_water": 0.03, "pool_tile": 0.2}


def photo_finish(bloom, vignette):
    """Compositor effect after the render: light spilling around highlights, corners a little darker. Kept in the saved file."""
    sc, g = bpy.context.scene, bpy.data.node_groups.new("PhotoFinish", "CompositorNodeTree")
    g.interface.new_socket("Image", in_out="INPUT", socket_type="NodeSocketColor")
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    n, l = g.nodes, g.links
    glare, mask, blur, ramp, mix = (n.new(k) for k in ("CompositorNodeGlare", "CompositorNodeEllipseMask", "CompositorNodeBlur", "ShaderNodeMapRange", "ShaderNodeMix"))
    for k, v in (("Type", "Bloom"), ("Quality", "High"), ("Threshold", 1.5), ("Strength", bloom), ("Size", 0.4)):
        glare.inputs[k].default_value = v
    mask.inputs["Size"].default_value = (0.85, 0.75)
    r = sc.render.resolution_x * 0.22
    blur.inputs["Size"].default_value = (r, r)
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 1 - vignette, 1.0
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    a, b = [x for x in mix.inputs if x.type == "RGBA"][:2]
    next(x for x in mix.inputs if x.type == "VALUE" and x.enabled).default_value = 1.0
    l.new(n.new("NodeGroupInput").outputs[0], glare.inputs["Image"])
    l.new(glare.outputs[0], a)
    l.new(mask.outputs[0], blur.inputs["Image"])
    l.new(blur.outputs[0], ramp.inputs["Value"])
    l.new(ramp.outputs[0], b)
    l.new(next(x for x in mix.outputs if x.type == "RGBA"), n.new("NodeGroupOutput").inputs[0])
    if hasattr(sc, "compositor_effects"):  # Blender 5.3 and later stack effects
        sc.compositor_effects.new("PhotoFinish").node_group = g
    else:
        sc.compositing_node_group = g


class Scene:
    def __init__(self, spec: dict):
        self.spec, self.atmosphere = spec, spec["atmosphere"]
        self.library = {**STANDARD, **spec["materials"]}
        self.cache: dict = {}
        self.names = ["background"]  # segment index -> element id
        self.tunnel = None  # set by the `tunnel` part
        self.ground = lambda x, y: 0.0  # terrain height, set by the terrain part
        self.decks: list = []  # (function x, y -> inside?, height), filled by the `deck` part

    # ------------------------------------------------------------ for part builders
    def element(self, name, build, *a):
        """Run `build` and mark every object it creates as belonging to `name`, unless a nested element already did."""
        before = set(bpy.data.objects)
        self.names.append(name)
        self.rng = random.Random(f"{self.spec['seed']}:{name}")  # editing one element leaves the others alone
        index = len(self.names) - 1
        build(*a)
        for o in set(bpy.data.objects) - before:
            if "segment" not in o:
                o["segment"] = index

    def base(self, x, y):
        """Height of whatever one can stand on at (x, y)."""
        return next((h for inside, h in self.decks if inside(x, y)), None) or (0.0 if self.tunnel else self.ground(x, y))

    def once(self, key, make):
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    def color(self, name):
        return tuple(self.library[name]["color"])

    def mat(self, name, power=None):
        """Material of the spec (or a standard one) by name; `power` is the brightness of a glowing one."""
        def make():
            q, a = self.library[name], self.atmosphere
            if q["kind"] == "glow":
                return MT.glow(name, self.color(name), power or q.get("power", 3.0))
            haze = dict(haze=a["haze_distance"], haze_color=tuple(a["haze"]), dust_amount=a["dust"], dust_top=a["dust_top"]) if q.get("outdoor") else {}
            return MT.material(name, tuple(q.get("color", (0.5, 0.5, 0.5))), q.get("rough", ROUGH.get(q["kind"], 0.5)), q.get("metal", 0.0), KINDS[q["kind"]](q), **haze)
        return self.once((name, power), make)

    def plain(self, name, color, rough=0.5, metal=0.0, build=None):
        return self.once(name, lambda: MT.material(name, color, rough, metal, build))

    dark = property(lambda self: self.mat("dark_metal"))
    bolt = property(lambda self: self.mat("bolts"))
    dark_steel = property(lambda self: self.mat("steel"))
    concrete = property(lambda self: self.mat("concrete"))
    glass = property(lambda self: self.mat("bottle"))

    def lamp(self, name, loc, energy, color, size, target):
        d = bpy.data.lights.new(name, "AREA")
        d.energy, d.color, d.size = energy, color, size
        o = bpy.data.objects.new(name, d)
        o.location, o.rotation_euler = loc, (V(target) - V(loc)).to_track_quat("-Z", "Y").to_euler()
        o.visible_camera = o.visible_glossy = False
        T.collection("Lights").objects.link(o)

    # ------------------------------------------------------------ whole scene
    def build_sky(self):
        a, sun = self.atmosphere, self.atmosphere["sun"]
        d = bpy.data.lights.new("Sun", "SUN")
        d.energy, d.color, d.angle = sun["power"], sun["color"], sun["angle"]
        o = bpy.data.objects.new("Sun", d)
        toward = V((math.sin(sun["azimuth"]) * math.cos(sun["elevation"]), math.cos(sun["azimuth"]) * math.cos(sun["elevation"]), math.sin(sun["elevation"])))
        o.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
        T.collection("Lights").objects.link(o)
        world = bpy.context.scene.world = bpy.data.worlds.new("Sky")
        world.use_nodes = True
        n, k = world.node_tree.nodes, world.node_tree.links
        bg = next(x for x in n if x.type == "BACKGROUND")
        tc, sep, rp = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeValToRGB")
        k.new(tc.outputs["Generated"], sep.inputs[0])
        k.new(sep.outputs["Z"], rp.inputs[0])
        e = rp.color_ramp.elements
        low, mid, high = a["sky"]
        e[0].position, e[0].color, e[1].position, e[1].color = 0.0, (*low, 1), 0.5, (*high, 1)
        e.new(0.15).color = (*mid, 1)
        k.new(MT.cloudy(n, k, rp.outputs[0], a["clouds"], tuple(a["cloud_color"])) if a["clouds"] else rp.outputs[0], bg.inputs[0])
        if "sky_light" in a:  # the camera sees the blue sky, but objects are lit by a paler one, as in a white-balanced photo
            seen, path, mix = bg.inputs[0].links[0].from_socket, n.new("ShaderNodeLightPath"), n.new("ShaderNodeMixRGB")
            k.new(path.outputs["Is Camera Ray"], mix.inputs[0])
            k.new(MT.times(n, k, seen, tuple(a["sky_light"]), "MIX", 0.6), mix.inputs[1])
            k.new(seen, mix.inputs[2])
            k.new(mix.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = a["sky_power"]
        for q in a["lamps"]:
            self.lamp(q["name"], V(q["at"]), q["power"], q["color"], q["size"], V(q["target"]))

    def build_camera(self):
        c = self.spec["camera"]
        cam = bpy.data.cameras.new("Camera")
        cam.lens, cam.sensor_width, cam.clip_end = c["lens_mm"], 36, 5000
        o = bpy.data.objects.new("Camera", cam)
        o.location, o.rotation_euler = c["position"], (math.pi / 2 + c["pitch"], 0, -c["yaw"])
        bpy.context.scene.collection.objects.link(o)
        bpy.context.scene.camera = o
        finish = self.spec["atmosphere"].get("finish")
        if finish:
            cam.dof.use_dof, cam.dof.aperture_fstop, cam.dof.focus_distance = True, finish["fstop"], finish["focus"]
            photo_finish(finish["bloom"], finish["vignette"])
        return o

    def build(self):
        import scene_gen.parts  # noqa: F401  registers the part builders

        for e in [*self.spec["structure"], *self.spec["items"]]:
            self.element(e["id"], PARTS[e["type"]], self, e)
        self.build_sky()
        return self.build_camera()
