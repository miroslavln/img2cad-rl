"""Build an Unreal 5.9 level from the files of scene_gen/unreal/export.py. Runs inside Unreal, once per stage:

    build_level.py EXPORT_DIR NAME assets      imports textures, materials and meshes
    build_level.py EXPORT_DIR NAME level       places everything (needs the full editor: actors cannot be placed in a commandlet)

scene_gen/unreal/run.py makes the project and calls this. Units: light and glow keep Blender's numbers, read as candela and
nits, and the exposure is fixed to match the Blender picture. Blender's y axis points the other way in Unreal.
"""

import json
import math
import struct
import sys
import zlib
from pathlib import Path

import unreal

SRC, NAME, STAGE = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
ROOT = f"/Game/{NAME}"
L = json.loads((SRC / "level.json").read_text(encoding="utf-8"))
MEL, EAL = unreal.MaterialEditingLibrary, unreal.EditorAssetLibrary
MP = unreal.MaterialProperty
tools = unreal.AssetToolsHelpers.get_asset_tools()


def say(*a):
    unreal.log_warning("VEF " + " ".join(str(x) for x in a))


# ---------------------------------------------------------------- textures
def tiny_png(path, rgb):
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    row = b"\0" + bytes(rgb) * 8
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * 8)) + chunk(b"IEND", b""))


def import_files(files, folder):
    tasks = []
    for f in files:
        t = unreal.AssetImportTask()
        t.filename, t.destination_path, t.automated, t.replace_existing, t.save = str(f), folder, True, True, False
        tasks.append(t)
    tools.import_asset_tasks(tasks)


def textures():
    tiny_png(SRC / "textures" / "T_White_color.png", (255, 255, 255))
    tiny_png(SRC / "textures" / "T_White_rough.png", (255, 255, 255))
    tiny_png(SRC / "textures" / "T_Flat_normal.png", (128, 128, 255))
    files = sorted((SRC / "textures").glob("*.png"))
    import_files(files, f"{ROOT}/Textures")
    out = {}
    for f in files:
        t = unreal.load_asset(f"{ROOT}/Textures/{f.stem}")
        if f.stem.endswith("_normal"):
            t.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
            t.set_editor_property("srgb", False)
            t.set_editor_property("flip_green_channel", True)  # baked the OpenGL way
        elif not f.stem.endswith("_color"):
            t.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS)
            t.set_editor_property("srgb", False)
        out[f.name] = t
    return out


# ---------------------------------------------------------------- materials
class Graph:
    """Small helper to wire a parent material."""

    def __init__(self, name, **props):
        path = f"{ROOT}/Materials/{name}"
        self.m = unreal.load_asset(path) if EAL.does_asset_exist(path) else None
        if self.m:  # rewire it in place: other assets refer to it
            MEL.delete_all_material_expressions(self.m)
        self.m = self.m or tools.create_asset(name, f"{ROOT}/Materials", unreal.Material, unreal.MaterialFactoryNew())
        for k, v in props.items():
            self.m.set_editor_property(k, v)
        self.n = 0

    def node(self, kind, **props):
        self.n += 1
        e = MEL.create_material_expression(self.m, getattr(unreal, "MaterialExpression" + kind), -300 * (1 + self.n // 8), 150 * (self.n % 8))
        for k, v in props.items():
            e.set_editor_property(k, v)
        return e

    def scalar(self, name, v):
        return self.node("ScalarParameter", parameter_name=name, default_value=v)

    def vector(self, name, v):
        return self.node("VectorParameter", parameter_name=name, default_value=unreal.LinearColor(*v, 1))

    def texture(self, name, tex, sampler):
        return self.node("TextureSampleParameter2D", parameter_name=name, texture=tex, sampler_type=getattr(unreal.MaterialSamplerType, "SAMPLERTYPE_" + sampler))

    def wire(self, a, b, pin, out=""):
        if not MEL.connect_material_expressions(a, out, b, pin):
            raise RuntimeError(f"cannot wire {a.get_name()} to {b.get_name()} {pin}")

    def op(self, kind, a, b, pins=("A", "B")):
        e = self.node(kind)
        self.wire(a, e, pins[0])
        self.wire(b, e, pins[1])
        return e

    def out(self, e, prop, pin=""):
        if not MEL.connect_material_property(e, pin, prop):
            raise RuntimeError(f"cannot connect {prop}")

    def done(self):
        MEL.recompile_material(self.m)
        return self.m


def surface(name, tex, **props):
    g = Graph(name, two_sided=True, **props)
    c = g.op("Multiply", g.texture("ColorMap", tex["T_White_color.png"], "COLOR"), g.vector("Tint", (1, 1, 1)))
    f = g.node("Fresnel", exponent=3.0, base_reflect_fraction=0.0)  # pile of velvet, bright at grazing angles
    k = g.op("Add", g.op("Multiply", f, g.scalar("Fuzz", 0.0)), g.node("Constant", r=1.0))
    g.out(g.op("Multiply", c, k), MP.MP_BASE_COLOR)
    for key, prop in (("Rough", MP.MP_ROUGHNESS), ("Metal", MP.MP_METALLIC)):
        t = g.node("ComponentMask", r=True, g=False, b=False, a=False)
        g.wire(g.texture(key + "Map", tex["T_White_rough.png"], "MASKS"), t, "")
        g.out(g.op("Multiply", t, g.scalar(key, 1.0 if key == "Rough" else 0.0)), prop)
    g.out(g.scalar("Specular", 0.5), MP.MP_SPECULAR)
    e = g.node("LinearInterpolate")
    g.wire(g.texture("NormalMap", tex["T_Flat_normal.png"], "NORMAL"), e, "A")
    g.wire(g.node("Constant3Vector", constant=unreal.LinearColor(0, 0, 1, 1)), e, "B")
    g.wire(g.scalar("Flatten", 0.0), e, "Alpha")
    g.out(e, MP.MP_NORMAL)
    return g


def parents(tex):
    p = dict(surface=surface("M_Surface", tex).done())
    g = surface("M_Varnish", tex, shading_model=unreal.MaterialShadingModel.MSM_CLEAR_COAT)
    g.out(g.scalar("Coat", 1.0), MP.MP_CUSTOM_DATA0)
    g.out(g.scalar("CoatRough", 0.06), MP.MP_CUSTOM_DATA1)
    p["varnish"] = g.done()
    g = surface("M_Velvet", tex, shading_model=unreal.MaterialShadingModel.MSM_CLOTH)
    g.out(g.vector("Sheen", (0.3, 0.02, 0.04)), MP.MP_SUBSURFACE_COLOR)
    g.out(g.scalar("Cloth", 0.35), MP.MP_CUSTOM_DATA0)
    p["velvet"] = g.done()
    g = Graph("M_Glow", two_sided=True)
    g.out(g.vector("Tint", (0.5, 0.5, 0.5)), MP.MP_BASE_COLOR)
    g.out(g.scalar("Rough", 0.6), MP.MP_ROUGHNESS)
    g.out(g.op("Multiply", g.vector("Glow", (1, 1, 1)), g.scalar("Strength", 1.0)), MP.MP_EMISSIVE_COLOR)
    p["glow"] = g.done()
    # drinking glasses have an inner and an outer wall: drawing the far sides too would pile up to white
    for key, name, sides in (("glass", "M_Glass", True), ("crystal", "M_Crystal", False)):
        p[key] = glass(name, sides)
    g = Graph("M_Sky", two_sided=True, shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
    g.out(g.vector("Glow", (1, 1, 1)), MP.MP_EMISSIVE_COLOR)
    p["sky"] = g.done()
    return p


def glass(name, sides):
    g = Graph(name, two_sided=sides, blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT, translucency_lighting_mode=unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    g.out(g.vector("Tint", (1, 1, 1)), MP.MP_BASE_COLOR)
    g.out(g.scalar("Rough", 0.03), MP.MP_ROUGHNESS)
    g.out(g.scalar("Metal", 0.0), MP.MP_METALLIC)
    e = g.node("LinearInterpolate")
    g.wire(g.scalar("Opacity", 0.05), e, "A")
    g.wire(g.scalar("EdgeOpacity", 0.6), e, "B")
    g.wire(g.node("Fresnel", exponent=4.0, base_reflect_fraction=0.0), e, "Alpha")
    g.out(e, MP.MP_OPACITY)
    return g.done()


def instance(name, parent, tex, scalars=(), vectors=(), maps=()):
    path = f"{ROOT}/Materials/{name}"
    m = unreal.load_asset(path) if EAL.does_asset_exist(path) else tools.create_asset(name, f"{ROOT}/Materials", unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(m, parent)
    for k, v in dict(scalars).items():
        MEL.set_material_instance_scalar_parameter_value(m, k, float(v))
    for k, v in dict(vectors).items():
        MEL.set_material_instance_vector_parameter_value(m, k, unreal.LinearColor(*v, 1))
    for k, v in dict(maps).items():
        MEL.set_material_instance_texture_parameter_value(m, k, tex[v])
    MEL.update_material_instance(m)
    return m


def material(q, p, tex):
    name, kind = "MI_" + q["asset"], q["kind"]
    if kind in ("glow", "lampshade", "alabaster"):
        glow, strength = q["glow"]
        base = [0.1 * x for x in glow] if kind == "alabaster" else q["color"]
        if kind == "lampshade":  # lit from inside, so paler than its own colour
            glow, base = [x + 0.45 * (1 - x) for x in glow], [x + 0.6 * (0.9 - x) for x in base]
        elif kind == "glow":  # Unreal keeps bright colours far more saturated than Blender does
            glow = [x + 0.3 * (1 - x) for x in glow]
        return instance(name, p["glow"], tex, dict(Strength=strength, Rough=q["rough_spec"]), dict(Glow=glow, Tint=base))
    if "glass" in q:
        g = q["glass"]
        if g["milky"]:  # daylight caught in frosted glass
            return instance(name, p["glow"], tex, dict(Strength=0.75, Rough=0.4), dict(Glow=g["color"], Tint=[0.7] * 3))
        if g["frost"]:
            return instance(name, p["glass"], tex, dict(Rough=0.5, Opacity=0.75, EdgeOpacity=0.9), dict(Tint=[0.5 * x for x in g["color"]]))
        dark = max(g["color"]) < 0.5  # bottles
        # clear glass is a mirror that shows only faintly, and more towards the edges; as a pale surface it would look like fog
        clear = not dark and kind != "pane"
        return instance(name, p["crystal" if clear else "glass"], tex, dict(Metal=0.0 if dark else 1.0, Opacity=0.75 if dark else 0.03, EdgeOpacity=0.95 if dark else 0.6 if clear else 0.5), dict(Tint=g["color"] if dark else [0.6 if clear else 0.95] * 3))
    maps = {k: q[f] for k, f in (("ColorMap", "color_map"), ("RoughMap", "rough_map"), ("MetalMap", "metal_map"), ("NormalMap", "normal_map")) if f in q}
    values = dict(Rough=1.0 if "rough_map" in q else q["rough"], Metal=1.0 if "metal_map" in q else q["metal"], Specular=min(1.0, q["specular"]), Fuzz=3.5 if kind == "velvet" else 0.0)
    values["Flatten"] = 0.85 if kind == "damask" else 0.0
    if kind == "old_mirror":
        values["Rough"] *= 0.25  # rougher silver turns grainy in real time
    elif values["Metal"] > 0.9 and "rough_map" not in q:
        values["Rough"] = max(0.22, values["Rough"])
    coat = q["coat"] > 0.3
    if coat:
        values.update(Coat=q["coat"], CoatRough=q["coat_rough"])
    return instance(name, p["varnish" if coat else "velvet" if kind == "velvet" else "surface"], tex, values, dict(Tint=(1, 1, 1) if "color_map" in q else q["color"]), maps)


# ---------------------------------------------------------------- meshes
def meshes(mats):
    folder = f"{ROOT}/Meshes"
    pipe = unreal.InterchangeGenericAssetsPipeline()
    pipe.set_editor_property("use_source_name_for_asset", False)
    pipe.material_pipeline.set_editor_property("import_materials", False)
    pipe.material_pipeline.texture_pipeline.set_editor_property("import_textures", False)
    for k, v in dict(build_nanite=False, generate_lightmap_u_vs=False, collision=False).items():
        try:
            pipe.mesh_pipeline.set_editor_property(k, v)
        except Exception as x:
            say("mesh option", k, x)
    par = unreal.ImportAssetParameters()
    par.set_editor_property("is_automated", True)
    par.set_editor_property("override_pipelines", [unreal.SoftObjectPath(pipe.get_path_name())])
    src = unreal.InterchangeManager.create_source_data(str(SRC / "meshes.glb"))
    unreal.InterchangeManager.get_interchange_manager_scripted().import_asset(folder, src, par)
    out, lost = {}, set()
    for path in EAL.list_assets(folder, recursive=True, include_folder=False):
        me = unreal.load_asset(path)
        if not isinstance(me, unreal.StaticMesh):
            continue
        for i, s in enumerate(me.static_materials):
            m = mats.get(str(s.material_slot_name))
            if m:
                me.set_material(i, m)
            else:
                lost.add(str(s.material_slot_name))
        me.get_editor_property("body_setup").set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        out[me.get_name()] = me
    say("meshes", len(out), "of", len(L["meshes"]), "missing", [x for x in L["meshes"] if x not in out][:5], "slots without material", sorted(lost)[:20])
    return out


# ---------------------------------------------------------------- level
flip = lambda v: unreal.Vector(v[0], -v[1], v[2])


def frame(m):
    """Blender matrix to an Unreal transform; also tells how skewed it is, which a transform cannot express."""
    c = [[m[r][k] * (1 if (r == 1) == (k == 1) else -1) for r in range(3)] for k in range(3)]  # columns, both sides flipped
    size = [math.sqrt(sum(x * x for x in v)) or 1e-6 for v in c]
    u = [[x / s for x in v] for v, s in zip(c, size)]
    cross = [u[0][1] * u[1][2] - u[0][2] * u[1][1], u[0][2] * u[1][0] - u[0][0] * u[1][2], u[0][0] * u[1][1] - u[0][1] * u[1][0]]
    if sum(a * b for a, b in zip(cross, u[2])) < 0:
        size[0], u[0] = -size[0], [-x for x in u[0]]
    skew = max(abs(sum(a * b for a, b in zip(u[i], u[j]))) for i, j in ((0, 1), (0, 2), (1, 2)))
    rot = unreal.MathLibrary.make_rotation_from_axes(*(unreal.Vector(*v) for v in u))
    return unreal.Vector(m[0][3] * 100, -m[1][3] * 100, m[2][3] * 100), rot, unreal.Vector(*size), skew


def level(found):
    levels, actors = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem), unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if EAL.does_asset_exist(f"{ROOT}/L_{NAME}"):  # build it afresh
        levels.load_level(f"{ROOT}/L_{NAME}")
        actors.destroy_actors(actors.get_all_level_actors())
    else:
        levels.new_level(f"{ROOT}/L_{NAME}")
    skewed = 0
    with unreal.ScopedSlowTask(len(L["placed"]), "Placing"):
        for q in L["placed"]:
            at, rot, size, skew = frame(q["matrix"])
            skewed += skew > 0.01
            a = actors.spawn_actor_from_object(found[q["mesh"]], at, rot)
            a.set_actor_scale3d(size)
            a.set_actor_label(q["name"])
            a.set_folder_path("Scene/" + q["element"])
            if q["glass"]:
                a.static_mesh_component.set_editor_property("cast_shadow", False)
    say("placed", len(L["placed"]), "skewed", skewed)

    def light(kind, q):
        a = actors.spawn_actor_from_class(kind, flip([100 * x for x in q["at"]]), unreal.MathLibrary.make_rot_from_x(flip(q["toward"])))
        a.set_actor_label(q["name"])
        a.set_folder_path("Lights")
        c = a.get_component_by_class(unreal.LightComponent)
        c.set_mobility(unreal.ComponentMobility.MOVABLE)
        c.set_light_color(unreal.LinearColor(*q["color"], 1))
        c.set_editor_property("specular_scale", 0.0 if q["type"] == "AREA" else 0.3)  # window lamps must not show up in mirrors
        return c
    for q in L["lights"]:
        if q["type"] == "SUN":
            light(unreal.DirectionalLight, q).set_intensity(q["power"])
            continue
        c = light(unreal.PointLight if q["type"] == "POINT" else unreal.RectLight, q)
        c.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
        c.set_editor_property("attenuation_radius", 900.0 if q["type"] == "POINT" else 1800.0)
        if q["type"] == "POINT":
            c.set_editor_property("source_radius", q["size"] * 100)
            c.set_intensity(q["power"] / (4 * math.pi))
        else:
            c.set_editor_property("source_width", q["size"] * 100)
            c.set_editor_property("source_height", q["size"] * 100)
            c.set_editor_property("barn_door_length", 0.0)
            c.set_intensity(q["power"] / math.pi)

    a = actors.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 500))
    a.set_folder_path("Lights")
    c = a.light_component
    c.set_mobility(unreal.ComponentMobility.MOVABLE)
    c.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
    cube = unreal.load_asset(f"{ROOT}/Textures/sky")
    say("sky", type(cube).__name__)
    c.set_editor_property("cubemap", cube)
    c.set_editor_property("lower_hemisphere_is_black", False)
    c.set_intensity(1.0)
    dome = actors.spawn_actor_from_object(unreal.load_asset("/Engine/BasicShapes/Sphere"), unreal.Vector(0, 0, 0))
    dome.set_actor_scale3d(unreal.Vector(3000, 3000, 3000))
    dome.set_actor_label("SkyDome")
    d = dome.static_mesh_component
    d.set_material(0, unreal.load_asset(f"{ROOT}/Materials/MI_Sky"))
    for k in ("cast_shadow", "affect_dynamic_indirect_lighting", "affect_distance_field_lighting", "visible_in_ray_tracing"):
        d.set_editor_property(k, False)
    d.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)

    fin = L["finish"]
    v = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0))
    v.set_editor_property("unbound", True)
    s = v.get_editor_property("settings")
    for k, x in dict(
        auto_exposure_method=unreal.AutoExposureMethod.AEM_MANUAL, auto_exposure_apply_physical_camera_exposure=False, auto_exposure_bias=-0.88, film_toe=0.4, bloom_intensity=fin.get("bloom", 0.2) * 2, vignette_intensity=0.3,
        lumen_scene_lighting_quality=2.0, lumen_final_gather_quality=2.0, lumen_reflection_quality=2.0, lumen_max_reflection_bounces=3, lumen_ray_lighting_mode=unreal.LumenRayLightingModeOverride.HIT_LIGHTING, lumen_front_layer_translucency_reflections=True,
    ).items():
        for key, val in (("override_" + k, True), (k, x)):
            try:
                s.set_editor_property(key, val)
            except Exception as err:
                say("post setting", key, str(err)[:120])
    v.set_editor_property("settings", s)

    at, _, _, _ = frame(L["camera"]["matrix"])
    m = L["camera"]["matrix"]
    look = unreal.MathLibrary.make_rot_from_xz(flip([-m[r][2] for r in range(3)]), flip([m[r][1] for r in range(3)]))
    cam = actors.spawn_actor_from_class(unreal.CineCameraActor, at, look)
    cam.set_actor_label("PhotoCamera")
    c, (w, h) = cam.get_cine_camera_component(), L["image"]
    back = c.get_editor_property("filmback")
    back.set_editor_property("sensor_width", 36.0)
    back.set_editor_property("sensor_height", 36.0 * h / w)
    c.set_editor_property("filmback", back)
    lens = c.get_editor_property("lens_settings")
    lens.set_editor_property("min_focal_length", 4.0)
    c.set_editor_property("lens_settings", lens)
    c.set_editor_property("current_focal_length", L["camera"]["lens_mm"])
    c.set_editor_property("current_aperture", fin.get("fstop", 8.0))
    focus = c.get_editor_property("focus_settings")
    focus.set_editor_property("manual_focus_distance", fin.get("focus", 4.0) * 100)
    c.set_editor_property("focus_settings", focus)
    actors.spawn_actor_from_class(unreal.PlayerStart, at, unreal.Rotator(0, 0, look.yaw)).set_actor_label("PlayerStart")


def main():
    if STAGE == "assets":
        tex = textures()
        p = parents(tex)
        mats = {q["asset"]: material(q, p, tex) for q in L["materials"].values()}
        say("textures", len(tex), "materials", len(mats))
        meshes(mats)
        import_files([SRC / "sky.hdr"], f"{ROOT}/Textures")
        instance("MI_Sky", p["sky"], tex, vectors=dict(Glow=L["sky_seen"]))
        EAL.save_directory(ROOT, only_if_is_dirty=False, recursive=True)
    else:
        level({n: unreal.load_asset(f"{ROOT}/Meshes/{n}") for n in L["meshes"]})
        if not unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level():
            raise RuntimeError("the level could not be saved: is the project open in another Unreal?")
    say("DONE", STAGE)


main()
