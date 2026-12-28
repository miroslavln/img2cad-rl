"""Editable Blender generators for what per-object 3D models do badly: pipes, cables, ribs, rock, planters, plants.

Runs inside Blender only (`import bpy`), so `blender_env/__init__.py` must not import it. Every generator takes plain
numbers and point lists, so a model can emit the same calls. `PhotoCamera` turns pixel traces of a photo into 3D points.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

import bpy
from mathutils import Matrix, Vector, noise

UP = Vector((0, 0, 1))


class PhotoCamera:
    """Pinhole camera looking along +Y, `height` above the floor (z=0), with the horizon at pixel row `horizon_v`."""

    def __init__(self, width: int, height_px: int, focal_px: float, height: float, horizon_v: float):
        self.w, self.h, self.f = width, height_px, focal_px
        self.pos = Vector((0, 0, height))
        self.tilt = math.atan((height_px / 2 - horizon_v) / focal_px)  # looking down is positive

    def ray(self, u: float, v: float) -> Vector:
        x, y = (u - self.w / 2) / self.f, (self.h / 2 - v) / self.f
        c, s = math.cos(self.tilt), math.sin(self.tilt)
        return Vector((x, c + y * s, -s + y * c))

    def at_depth(self, u: float, v: float, depth: float) -> Vector:
        d = self.ray(u, v)
        return self.pos + d * (depth / d.y)

    def on_floor(self, u: float, v: float, z: float = 0.0) -> Vector:
        d = self.ray(u, v)
        return self.pos + d * ((z - self.pos.z) / d.z)

    def on_plane(self, u: float, v: float, point: Vector, normal: Vector) -> Vector:
        d = self.ray(u, v)
        return self.pos + d * ((point - self.pos).dot(normal) / d.dot(normal))

    def create(self) -> bpy.types.Object:
        cam = bpy.data.cameras.new("Camera")
        cam.sensor_width, cam.lens, cam.clip_end = 36, 36 * self.f / self.w, 5000
        ob = bpy.data.objects.new("Camera", cam)
        ob.location, ob.rotation_euler = self.pos, (math.pi / 2 - self.tilt, 0, 0)
        bpy.context.scene.collection.objects.link(ob)
        bpy.context.scene.camera = ob
        return ob


# ---------------------------------------------------------------- basics
def collection(name: str) -> bpy.types.Collection:
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def add_mesh(name: str, verts, faces, mat=None, col: str = "Scene", smooth: bool = False, matrix: Optional[Matrix] = None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    if mat:
        me.materials.append(mat)
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    ob = bpy.data.objects.new(name, me)
    if matrix is not None:
        ob.matrix_world = matrix
    collection(col).objects.link(ob)
    return ob


def box(name, size, center, mat, col="Scene", bevel=0.0, rot_z=0.0, segments=3, parent: Optional[Matrix] = None):
    x, y, z = (s / 2 for s in size)
    v = [(a, b, c) for a in (-x, x) for b in (-y, y) for c in (-z, z)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    m = Matrix.Translation(center) @ Matrix.Rotation(rot_z, 4, "Z")
    ob = add_mesh(name, v, f, mat, col, smooth=bevel > 0, matrix=(parent @ m) if parent else m)
    if bevel:
        b = ob.modifiers.new("Bevel", "BEVEL")
        b.width, b.segments = min(bevel, min(size) * 0.49), segments
    return ob


def cylinder(name, a: Vector, b: Vector, r: float, mat, col="Scene", n: int = 32, bevel: float = 0.0):
    a, b = Vector(a), Vector(b)
    axis = b - a
    q = axis.to_track_quat("Z", "Y").to_matrix().to_4x4()
    ring = [(math.cos(2 * math.pi * i / n) * r, math.sin(2 * math.pi * i / n) * r) for i in range(n)]
    v = [(x, y, 0) for x, y in ring] + [(x, y, axis.length) for x, y in ring]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    ob = add_mesh(name, v, f, mat, col, smooth=False, matrix=Matrix.Translation(a) @ q)
    for p in ob.data.polygons[:n]:
        p.use_smooth = True
    if bevel:
        m = ob.modifiers.new("Bevel", "BEVEL")
        m.width, m.segments = bevel, 2
    return ob


def curve(name, points, radius, mat, col="Scene", cyclic=False, smooth=False, resolution=6):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", radius, resolution, True
    sp = cu.splines.new("NURBS" if smooth else "POLY")
    sp.points.add(len(points) - 1)
    for p, q in zip(sp.points, points):
        p.co = (*q, 1)
    sp.use_cyclic_u, sp.use_smooth = cyclic, True
    if smooth:
        sp.order_u, sp.use_endpoint_u, sp.resolution_u = 4, True, 6
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    collection(col).objects.link(ob)
    return ob


# ---------------------------------------------------------------- pipes and cables
def fillet(points: Sequence[Vector], radius: float, steps: int = 10) -> list[Vector]:
    """Round the corners of a polyline, as a pipe elbow does."""
    pts = [Vector(p) for p in points]
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        r = min(radius, (a - b).length * 0.48, (c - b).length * 0.48)
        p, q = b + (a - b).normalized() * r, b + (c - b).normalized() * r
        out += [p.lerp(b, t).lerp(b.lerp(q, t), t) for t in (i / steps for i in range(steps + 1))]
    return out + [pts[-1]]


def flange(center: Vector, axis: Vector, r: float, mat, bolt_mat, col="Pipes", bolts: int = 10):
    axis = Vector(axis).normalized()
    t = r * 0.16
    for s in (-1, 1):
        cylinder("Flange", center + axis * (s * t * 0.08), center + axis * (s * t * 1.1), r * 1.42, mat, col, bevel=r * 0.04)
    q = axis.to_track_quat("Z", "Y")
    for i in range(bolts):
        a = 2 * math.pi * i / bolts
        c = center + q @ Vector((math.cos(a) * r * 1.22, math.sin(a) * r * 1.22, 0))
        cylinder("Bolt", c - axis * t * 1.9, c + axis * t * 1.9, r * 0.085, bolt_mat, col, n=6)


def pipe(points, r: float, mat, bolt_mat, col="Pipes", elbow: float = 2.2, flanges: Sequence[float] = (), elbow_flanges=True):
    """Pipe along a polyline with rounded elbows. `flanges` are fractions of the length that get a bolted joint."""
    pts = [Vector(p) for p in points]
    ob = curve("Pipe", fillet(pts, r * elbow), r, mat, col, resolution=8)
    if elbow_flanges:
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            if (b - a).angle(c - b, 0) > 0.6:
                for o in (a, c):
                    k = min(r * elbow, (o - b).length * 0.48)
                    flange(b + (o - b).normalized() * k, o - b, r, mat, bolt_mat, col)
    seg = [(b - a).length for a, b in zip(pts, pts[1:])]
    for t in flanges:
        d = t * sum(seg)
        for a, b, s in zip(pts, pts[1:], seg):
            if d <= s + 1e-6:
                flange(a.lerp(b, d / s), b - a, r, mat, bolt_mat, col)
                break
            d -= s
    return ob


def valve(base: Vector, axis: Vector, r_pipe: float, wheel_r: float, stem: float, body_mat, wheel_mat, col="Pipes", spokes=5):
    """Hand-wheel valve: body on the pipe, stem along `axis`, spoked wheel."""
    axis = Vector(axis).normalized()
    top = base + axis * stem
    cylinder("ValveBody", base, base + axis * stem * 0.45, r_pipe * 0.75, body_mat, col, bevel=r_pipe * 0.06)
    flange(base + axis * stem * 0.45, axis, r_pipe * 0.72, body_mat, body_mat, col, 8)
    cylinder("ValveStem", base, top + axis * wheel_r * 0.12, wheel_r * 0.09, body_mat, col, n=16)
    cylinder("ValveHub", top - axis * wheel_r * 0.1, top + axis * wheel_r * 0.1, wheel_r * 0.2, wheel_mat, col, n=20)
    q = axis.to_track_quat("Z", "Y")
    at = lambda a, k=1.0: top + q @ Vector((math.cos(a) * wheel_r * k, math.sin(a) * wheel_r * k, 0))
    curve("ValveWheel", [at(2 * math.pi * i / 40) for i in range(40)], wheel_r * 0.1, wheel_mat, col, cyclic=True)
    for i in range(spokes):
        curve("ValveSpoke", [top, at(2 * math.pi * i / spokes)], wheel_r * 0.065, wheel_mat, col)


def cable_bundle(points, n: int, spread: float, r: float, mats, col="Cables", sag: float = 0.0, seed: int = 0, clamps=(), clamp_mat=None):
    """`n` cables following one path, each with its own offset and slack."""
    rng = random.Random(seed)
    pts = [Vector(p) for p in points]
    along = (pts[-1] - pts[0]).normalized()
    side = along.cross(UP) if abs(along.z) < 0.9 else Vector((1, 0, 0))
    side.normalize()
    lift = side.cross(along).normalized()
    m = 14
    seg = len(pts) - 1

    def path(t):
        i = min(int(t * seg), seg - 1)
        return pts[i].lerp(pts[i + 1], t * seg - i)

    for k in range(n):
        off = lift * ((k / max(n - 1, 1) - 0.5) * spread) + side * rng.uniform(-1, 1) * r * 1.5
        s, ph = sag * rng.uniform(0.6, 1.25), rng.uniform(0, 6.28)
        line = [path(i / m) + off - UP * s * 4 * (i / m) * (1 - i / m) + lift * math.sin(i * 0.9 + ph) * r * 0.7 for i in range(m + 1)]
        curve("Cable", line, r * rng.uniform(0.75, 1.2), rng.choice(mats), col, smooth=True, resolution=3)
    for t in clamps:
        c = path(t) - UP * sag * 4 * t * (1 - t)
        h, d = lift * (spread / 2 + r * 2), side * r * 3.2
        curve("CableClamp", [c - h - d, c + h - d, c + h + d, c - h + d], r * 0.5, clamp_mat or mats[0], col, cyclic=True)


# ---------------------------------------------------------------- arches
class Arch:
    """Stilted half-ellipse standing on floor points `left` and `right`; `t` runs 0 (left foot) to 1 (right foot)."""

    def __init__(self, left, right, apex: float, spring: float = 1.5):
        self.l, self.r = Vector((*left, 0)), Vector((*right, 0))
        self.apex, self.spring = apex, spring
        self.dir = (self.r - self.l).normalized()
        self.normal = Vector((self.dir.y, -self.dir.x, 0))  # towards the viewer when left is left of right

    def point(self, t: float, grow: float = 0.0) -> Vector:
        a = (self.r - self.l).length / 2
        rise = self.apex - self.spring
        total = 2 * self.spring + math.pi * (a + rise) / 2
        s = t * total
        c = (self.l + self.r) / 2
        if s < self.spring:
            return c - self.dir * (a + grow) + UP * s
        if s > total - self.spring:
            return c + self.dir * (a + grow) + UP * (total - s)
        th = math.pi * (s - self.spring) / (total - 2 * self.spring)
        return c - self.dir * math.cos(th) * (a + grow) + UP * (self.spring + math.sin(th) * (rise + grow))


def rib(arch: Arch, profile: Sequence[tuple[float, float]], mat, col="Structure", n: int = 120, bolt_mat=None, bolts: int = 0, bolt_at=(0.0, 0.0)):
    """Sweep a closed `(outward, towards_viewer)` profile along an arch."""
    v, f, k = [], [], len(profile)
    for i in range(n + 1):
        for g, d in profile:
            v.append(arch.point(i / n, g) + arch.normal * d)
    for i in range(n):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            f.append((a, b, b + k, a + k))
    ob = add_mesh("Rib", v, f, mat, col)
    b = ob.modifiers.new("Bevel", "BEVEL")
    b.width, b.segments, b.limit_method = 0.02, 2, "ANGLE"
    for i in range(bolts):
        p = arch.point((i + 0.5) / bolts, bolt_at[0]) + arch.normal * bolt_at[1]
        cylinder("RibBolt", p, p + arch.normal * 0.035, 0.035, bolt_mat or mat, col, n=6)
    return ob


# ---------------------------------------------------------------- rock
def vector_noise(q: Vector) -> Vector:
    """Repeatable stand-in for `mathutils.noise.noise_vector`, whose values change from one Blender run to the next."""
    return Vector((noise.noise(q), noise.noise(q + Vector((31.4, 7.7, 12.9))), noise.noise(q + Vector((5.3, 41.1, 23.6)))))


def _facets(q: Vector, tilt: float) -> tuple[float, float]:
    """Broken-rock pattern: every Voronoi cell is a flat face with its own slant and depth. Returns (height, crack 0..1)."""
    d, pts = noise.voronoi(q)
    c = pts[0]
    r = noise.cell_vector(c * 7.31 + Vector((3.1, 1.7, 9.2)))
    slant = Vector((r.x - 0.5, r.y - 0.5, r.z - 0.5)) * 2
    return (q - c).dot(slant) * tilt + (r.x - 0.5) * 0.5, min(1.0, (d[1] - d[0]) * 11.0)


def rock_relief(p: Vector, scale: float, amp: float, seed: float = 0.0, strata: float = 0.0) -> tuple[float, float]:
    """Displacement and exposure (0 deep in a crack, 1 on an open face) of fractured rock; `strata` adds level beds."""
    q = p / scale + Vector((seed, seed * 1.7, seed * 0.3))
    warp = q + vector_noise(q * 1.1) * 0.3 + vector_noise(q * 5) * 0.07
    big, c1 = _facets(Vector((warp.x, warp.y, warp.z * 0.62)), 1.25)
    small, c2 = _facets(Vector((warp.x * 2.9, warp.y * 2.9, warp.z * 2.1 + 5)), 1.1)
    h = 0.6 * noise.fractal(q * 0.55, 1.0, 2.0, 3) + 0.62 * big + 0.2 * small - 0.16 * (1 - c1) ** 2 - 0.04 * (1 - c2) ** 2
    h += 0.1 * noise.fractal(q * 6, 0.6, 2.0, 5)
    if strata:
        z = p.z / (scale * 0.42) + 0.5 * noise.noise(q * 0.7)
        bed = z % 1.0
        h += strata * ((noise.cell(Vector((math.floor(z) + 0.5, seed, 0.5))) - 0.5) * 0.9 - 0.5 * max(0.0, 1 - bed * 7))
        c1 = min(c1, 0.25 + bed * 5)
    return amp * h, min(1.0, 0.25 + 0.75 * c1) * (0.55 + 0.45 * c2)


def rock_sheet(name, surface: Callable[[float, float], Vector], nu: int, nv: int, mat, inward: Callable[[Vector], Vector], amp=0.5, scale=1.6, seed=0.0, keep=None, col="Rock", taper=None, strata=0.0):
    """Displaced rock surface over `surface(s, t)` in [0,1]^2; `inward(p)` points into the room; `keep(s,t)` can cut holes and `taper(s,t)` scales the relief."""
    v, f, shade = [], [], []
    for i in range(nu + 1):
        for j in range(nv + 1):
            p = surface(i / nu, j / nv)
            h, open_face = rock_relief(p, scale, amp, seed, strata)
            v.append(p + inward(p) * h * (taper(i / nu, j / nv) if taper else 1.0))
            shade.append(open_face)
    w = nv + 1
    for i in range(nu):
        for j in range(nv):
            if keep is None or keep((i + 0.5) / nu, (j + 0.5) / nv):
                f.append((i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j))
    ob = add_mesh(name, v, f, mat, col, smooth=True)
    ob.data.attributes.new("exposure", "FLOAT", "POINT").data.foreach_set("value", shade)  # darkens cracks in the material
    return ob


# ---------------------------------------------------------------- planters and plants
def extrude_outline(name, outline: Sequence[tuple[float, float]], z0: float, z1: float, mat, col="Furniture", bevel=0.03):
    n = len(outline)
    v = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    ob = add_mesh(name, v, f, mat, col)
    for p in ob.data.polygons[:n]:
        p.use_smooth = True
    if bevel:
        b = ob.modifiers.new("Bevel", "BEVEL")
        b.width, b.segments, b.limit_method = bevel, 3, "ANGLE"
    return ob


def rounded_path_outline(path: Sequence[tuple[float, float]], half_width: float, cap: int = 28) -> list[tuple[float, float]]:
    """Outline of a constant-width strip with round ends along a 2D path."""
    p = [Vector((x, y)) for x, y in path]
    left, right = [], []
    for i, c in enumerate(p):
        d = (p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)]).normalized()
        nrm = Vector((-d.y, d.x)) * half_width
        left.append(c + nrm)
        right.append(c - nrm)

    def arc(center, start):
        a0 = math.atan2(start.y - center.y, start.x - center.x)
        return [center + Vector((math.cos(a0 - math.pi * k / cap), math.sin(a0 - math.pi * k / cap))) * half_width for k in range(1, cap)]

    out = left + arc(p[-1], left[-1]) + right[::-1] + arc(p[0], right[0])
    return [(q.x, q.y) for q in reversed(out)]


def leaf_mesh(kind: str, mat, seed: int = 0) -> bpy.types.Mesh:
    """One stem with its leaf (`broad`) or a feathered frond (`palm`, `fern`), length about 1 along an arching path."""
    rng = random.Random(seed)
    v, f = [], []
    droop = rng.uniform(0.5, 0.95)
    mid = lambda t: Vector((t * 0.78, 0, 0.75 * t - droop * t * t * 0.75))

    def strip(a, tip, side, width, n, fold):
        base = len(v)
        for i in range(n + 1):
            t = i / n
            w = width * math.sin(math.pi * min(1, 0.06 + t * 0.94)) ** 0.7
            c = a.lerp(tip, t) - UP * (0.12 * (tip - a).length * t * t)
            v.extend([c + side * w + UP * fold * w, c, c - side * w + UP * fold * w])
        for i in range(n):
            k = base + 3 * i
            f.extend([(k, k + 1, k + 4, k + 3), (k + 1, k + 2, k + 5, k + 4)])

    n = 10
    if kind == "broad":
        for i in range(n):  # stem
            a, b = mid(i / n * 0.45), mid((i + 1) / n * 0.45)
            k, s = len(v), Vector((0, 0.008, 0))
            v.extend([a - s, a + s, b + s, b - s])
            f.append((k, k + 1, k + 2, k + 3))
        base = len(v)
        m, width = 12, rng.uniform(0.13, 0.2)
        for i in range(m + 1):
            t = i / m
            w = width * (math.sin(math.pi * t ** 0.72) ** 0.8 if 0 < t < 1 else 0.02)
            c = mid(0.45 + 0.55 * t)
            wave = 0.02 * math.sin(t * 14 + seed)
            v.extend([c + Vector((0, w, 0.3 * w + wave)), c + Vector((0, w * 0.5, 0.1 * w)), c, c + Vector((0, -w * 0.5, 0.1 * w)), c + Vector((0, -w, 0.3 * w - wave))])
        for i in range(m):
            for j in range(4):
                k = base + 5 * i + j
                f.append((k, k + 1, k + 6, k + 5))
    else:
        pairs, length = (22, 0.36) if kind == "palm" else (26, 0.17)
        for i in range(pairs):
            t = 0.16 + 0.84 * i / pairs
            c, ahead = mid(t), (mid(min(1, t + 0.02)) - mid(t - 0.02)).normalized()
            ln = length * math.sin(math.pi * (0.12 + 0.86 * (i / pairs) ** 0.8)) ** 0.6 * rng.uniform(0.85, 1.1)
            for s in (-1, 1):
                d = (Vector((0, s, 0)) * 0.8 + ahead * 0.62 - UP * 0.1).normalized()
                strip(c, c + d * ln, ahead, 0.012 if kind == "palm" else 0.014, 4, 0.2)
        k = len(v)
        for i in range(n + 1):
            v.extend([mid(i / n) - Vector((0, 0.007, 0)), mid(i / n) + Vector((0, 0.007, 0))])
        f.extend([(k + 2 * i, k + 2 * i + 1, k + 2 * i + 3, k + 2 * i + 2) for i in range(n)])
    me = bpy.data.meshes.new(f"Leaf_{kind}")
    me.from_pydata([tuple(p) for p in v], [], f)
    me.materials.append(mat)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    return me


def plant(base: Vector, size: float, meshes: Sequence[bpy.types.Mesh], leaves: int, rng: random.Random, col="Plants", upright: float = 0.35):
    """Rosette of linked leaf meshes growing from `base`."""
    for i in range(leaves):
        a = i * 2.39996 + rng.uniform(-0.3, 0.3)
        t = (i + 0.5) / leaves
        pitch = -(1.25 - t * 1.25) * (1 - upright) - upright * 0.5 + rng.uniform(-0.15, 0.15)
        s = size * rng.uniform(0.7, 1.1) * (0.7 + 0.4 * t)
        ob = bpy.data.objects.new("Leaf", rng.choice(meshes))
        ob.matrix_world = (
            Matrix.Translation(Vector(base) + Vector((math.cos(a), math.sin(a), 0)) * size * 0.06)
            @ Matrix.Rotation(a, 4, "Z") @ Matrix.Rotation(pitch, 4, "Y") @ Matrix.Rotation(rng.uniform(-0.35, 0.35), 4, "X") @ Matrix.Scale(s, 4)
        )
        collection(col).objects.link(ob)


# ---------------------------------------------------------------- lounge furniture
def lounge_seat(center: Vector, facing: float, seats: int, leather, metal, pillows=0, col="Furniture", pillow_mat=None, seat_w=0.72, depth=0.92, height=0.76, scale=1.0):
    """Boxy leather armchair (`seats=1`) or sofa; `facing` is the yaw in radians of the direction the sitter looks."""
    arm = 0.17
    w = seats * seat_w + 2 * arm
    m = Matrix.Translation(center) @ Matrix.Rotation(facing - math.pi / 2, 4, "Z") @ Matrix.Scale(scale, 4)  # local +Y is the front
    put = lambda n, s, c, mt, b, sg=4: box(n, s, c, mt, col, b, 0, sg, m)
    put("SeatPlinth", (w - 0.12, depth - 0.14, 0.09), (0, 0, 0.06), metal, 0.01)
    put("SeatBase", (w - 0.02, depth - 0.04, 0.2), (0, 0, 0.2), leather, 0.035)
    put("SeatBack", (w - 0.04, 0.2, height - 0.12), (0, -depth / 2 + 0.11, 0.12 + (height - 0.12) / 2), leather, 0.06)
    for s in (-1, 1):
        put("SeatArm", (arm, depth, 0.5), (s * (w / 2 - arm / 2), 0, 0.36), leather, 0.05)
    for i in range(seats):
        x = (i - (seats - 1) / 2) * seat_w
        put("SeatCushion", (seat_w - 0.015, depth - 0.26, 0.17), (x, 0.09, 0.375), leather, 0.06, 5)
        c = put("BackCushion", (seat_w - 0.03, 0.17, 0.35), (x, -depth / 2 + 0.29, 0.57), leather, 0.075, 5)
        c.matrix_world = c.matrix_world @ Matrix.Rotation(-0.17, 4, "X")
    for i in range(pillows):
        p = put("Pillow", (0.44, 0.15, 0.42), (((i + 0.5) / pillows - 0.5) * seats * seat_w * 0.9, 0.0, 0.68), pillow_mat or leather, 0.07, 5)
        p.matrix_world = p.matrix_world @ Matrix.Rotation(-0.4, 4, "X") @ Matrix.Rotation(0.3 - 0.5 * i, 4, "Y")


def stool(center: Vector, height: float, seat_mat, metal, col="Furniture"):
    c = Vector(center)
    cylinder("StoolSeat", c + UP * (height - 0.07), c + UP * height, 0.19, seat_mat, col, bevel=0.025)
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        d = Vector((math.cos(a), math.sin(a), 0))
        curve("StoolLeg", [c + d * 0.22, c + d * 0.15 + UP * (height - 0.07)], 0.013, metal, col)
    curve("StoolRing", [c + Vector((math.cos(k * math.pi / 12), math.sin(k * math.pi / 12), 0)) * 0.195 + UP * 0.26 for k in range(24)], 0.01, metal, col, cyclic=True)
