"""Core animation utilities: easing, tracks, loopable noise, action baking.

All clips are evaluated procedurally at 30 fps: a clip function `pose_fn(t)` puts the
Poser into the desired state for time t (seconds), then `bake_clip` samples it frame by
frame and writes quaternion/location/scale F-curves into a Blender Action.
"""
import math
import random

import numpy as np
from mathutils import Quaternion, Vector

FPS = 30


# ----------------------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = clamp(x)
    return x * x * x * (x * (6 * x - 15) + 10)


def ease_in(x, p=2.0):
    return clamp(x) ** p


def ease_out(x, p=2.0):
    return 1 - (1 - clamp(x)) ** p


def lerp(a, b, t):
    return a + (b - a) * t


def vlerp(a, b, t):
    a = Vector(a)
    b = Vector(b)
    return a + (b - a) * t


def remap(x, a, b, c=0.0, d=1.0, cl=True):
    """Map x from [a,b] to [c,d]; clamp optionally."""
    if b == a:
        u = 1.0 if x >= b else 0.0
    else:
        u = (x - a) / (b - a)
    if cl:
        u = clamp(u)
    return c + (d - c) * u


def pulse(x, center, width, power=2.0):
    """Smooth bump: 1 at center, 0 outside +-width/2."""
    d = abs(x - center) / (width * 0.5)
    if d >= 1.0:
        return 0.0
    return (1 - d * d) ** power


def bell(x):
    """0..1..0 over x in [0,1]."""
    x = clamp(x)
    return math.sin(math.pi * x)


def window(t, t0, t1, fade_in=0.1, fade_out=0.1):
    """Smooth window: 0 before t0, 1 in [t0+fade_in, t1-fade_out], 0 after t1."""
    if t <= t0 or t >= t1:
        return 0.0
    a = smooth((t - t0) / max(fade_in, 1e-6))
    b = smooth((t1 - t) / max(fade_out, 1e-6))
    return min(a, b)


# ----------------------------------------------------------------------------- tracks
class Track:
    """Keyframe track: keys = [(time, value, ease)] with Catmull-Rom/Hermite interpolation."""

    def __init__(self, keys, ease=smooth):
        self.keys = sorted(keys, key=lambda k: k[0])
        self.ease = ease

    def at(self, t):
        ks = self.keys
        if t <= ks[0][0]:
            return ks[0][1]
        if t >= ks[-1][0]:
            return ks[-1][1]
        for i in range(len(ks) - 1):
            t0, v0 = ks[i][0], ks[i][1]
            t1, v1 = ks[i + 1][0], ks[i + 1][1]
            if t0 <= t <= t1:
                u = (t - t0) / max(t1 - t0, 1e-9)
                e = ks[i + 1][2] if len(ks[i + 1]) > 2 else self.ease
                w = e(u)
                if isinstance(v0, (int, float)):
                    return v0 + (v1 - v0) * w
                return Vector(v0) + (Vector(v1) - Vector(v0)) * w
        return ks[-1][1]


def sum3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul3(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


# ----------------------------------------------------------------------------- noise
def smooth_noise(t, seed=0, rate=1.0):
    """Deterministic smooth noise in [-1, 1] (sum of incommensurate sines)."""
    rnd = random.Random(seed)
    ph = [rnd.uniform(0, 6.283) for _ in range(4)]
    f = [1.0, 1.73, 2.91, 4.37]
    w = [0.55, 0.25, 0.14, 0.06]
    s = 0.0
    for i in range(4):
        s += w[i] * math.sin(6.283 * rate * f[i] * t + ph[i])
    return s


def loop_noise(t, period, seed=0, harmonics=4):
    """Smooth periodic noise locked to `period` (for seamless loops)."""
    rnd = random.Random(seed)
    s = 0.0
    tot = 0.0
    for k in range(1, harmonics + 1):
        amp = 1.0 / k
        s += amp * math.sin(2 * math.pi * k * t / period + rnd.uniform(0, 6.283))
        tot += amp
    return s / tot


def loop_noise0(t, period, seed=0, harmonics=4):
    """Loopable noise that is exactly 0 at t=0 (so a loop starts on the rest pose)."""
    return loop_noise(t, period, seed, harmonics) - loop_noise(0.0, period, seed, harmonics)


# ----------------------------------------------------------------------------- baking
def _fcurve(cb, data_path, index, frames, values, interp="LINEAR"):
    fc = cb.fcurves.new(data_path, index=index)
    n = len(frames)
    fc.keyframe_points.add(n)
    kp = fc.keyframe_points
    for i in range(n):
        kp[i].co = (frames[i], values[i])
        kp[i].interpolation = interp
    fc.update()
    return fc


def bake_action(arm, name, pose_fn, duration, loop=True, step=1, scales=None):
    """Sample pose_fn(t) over [0, duration] and store an Action on the armature.

    pose_fn(t) must leave the scene in the desired pose; it is called with t in seconds.
    Returns the created Action.
    """
    if duration <= 0 or step < 1 or not isinstance(step, int):
        raise ValueError("duration must be positive and step a positive integer")
    # glTF frames live on the 30 fps grid, but many authored durations (e.g.
    # 0.68 s) do not. Always evaluate the final key at the actual clip endpoint:
    # otherwise looping clips jump at the seam and one-shots can stop mid-pose.
    last = max(1, round(duration * FPS))
    indices = list(range(0, last, step)) + [last]
    frames = [float(i + 1) for i in indices]
    times = [min(i / FPS, duration) for i in indices[:-1]] + [duration]
    bones = [b.name for b in arm.data.bones]
    quats = {b: [] for b in bones}
    locs = {b: [] for b in bones}
    sc = {b: [] for b in bones}
    prev = {}
    for t in times:
        res = pose_fn(t)
        if isinstance(res, tuple):
            ch, scales_dict = res
        else:
            ch, scales_dict = res, {}
        if scales_dict is None:
            scales_dict = {}
        for b in bones:
            q, l = ch[b]
            q = Quaternion(q)
            if b in prev and prev[b].dot(q) < 0:
                q = -q
            prev[b] = q
            quats[b].append((q.w, q.x, q.y, q.z))
            locs[b].append((l.x, l.y, l.z))
            sc[b].append(scales_dict.get(b, 1.0))
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    arm.animation_data_create()
    arm.animation_data.action = act
    slot = act.slots.new(id_type="OBJECT", name=arm.name)
    layer = act.layers.new("Layer")
    strip = layer.strips.new(type="KEYFRAME")
    cb = strip.channelbag(slot, ensure=True)
    n = len(frames)
    for b in bones:
        qpath = f'pose.bones["{b}"].rotation_quaternion'
        for i in range(4):
            vals = [quats[b][k][i] for k in range(n)]
            _fcurve(cb, qpath, i, frames, vals)
        lpath = f'pose.bones["{b}"].location'
        for i in range(3):
            vals = [locs[b][k][i] for k in range(n)]
            if any(abs(v) > 1e-7 for v in vals):
                _fcurve(cb, lpath, i, frames, vals)
        spath = f'pose.bones["{b}"].scale'
        svals = [sc[b][k] for k in range(n)]
        if max(svals) - min(svals) > 1e-7 or abs(svals[0] - 1.0) > 1e-7:
            for i in range(3):
                _fcurve(cb, spath, i, frames, svals)
    arm.animation_data.action = None
    # store scale values on the action for the weapon hide/show helper
    if any(abs(sc[b][k] - 1.0) > 1e-6 for b in bones for k in range(n)):
        act["has_scales"] = True
    act["duration"] = duration
    act["fps"] = FPS
    act["loop"] = bool(loop)
    return act


import bpy  # noqa: E402  (imported after helpers so the module can be imported without bpy only for pure-math tests)
