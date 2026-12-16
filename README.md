# SWAT × AK-74M — FPS Animation Pack (Bodycam style)

An animation pack for a first-person SWAT operator holding an AK-74M,
built in the spirit of *Bodycam* (Reissad Studio): bladed tactical stances, realistic recoil,
stress-dependent reloads, fumbles, weapon inspect and mag-check.

**Deliverable:** [`release/swat_ak74m_animation_pack.glb`](release/swat_ak74m_animation_pack.glb) — 12.4 MB, 29 clips, 30 fps, glTF 2.0 binary.
**Interactive preview:** open `release/viewer/index.html` in a browser (needs to be served over HTTP, e.g. `python3 -m http.server --directory release`).
**Clip manifest** (durations, loops, gameplay events): [`release/clips.json`](release/clips.json).

## What is in the pack

Meshes: `Operator_Body` + `Operator_Head` (SWAT operator, ~1.84 m, NVG on helmet), `AK74M` (rifle with
operating parts: bolt, trigger, selector, magazine, mag release), `AK_FreshMag` (spare magazine).
One armature `OperatorRig` (62 bones; includes `Camera_FPV` chest bodycam bone and `Camera_ADS` eye-level
aiming camera bone attached to the Head). All clips are **in-place** (root stays at origin).
Clips use different starting and ending stances; blend between compatible poses in the game.

| Group | Clips |
|---|---|
| Stances / idle | `idle_lowready`, `idle_ads`, `idle_crouch`, `idle_ads_crouch`, `ads_in`, `ads_out` |
| Locomotion | `walk_lowready`, `walk_ads`, `run_lowready`, `sprint`, `walk_crouch`, `walk_ads_crouch` |
| Firing | `fire_ads_single`, `fire_ads_burst`, `fire_ads_auto`, `fire_crouch_ads_single`, `fire_crouch_ads_burst`, `fire_hip_single`, `fire_hip_auto`, `fire_crouch_hip_auto` |
| Reloads (7) | `reload_calm_tactical`, `reload_calm_empty`, `reload_calm_speed`, `reload_stressed_tactical`, `reload_stressed_empty`, `reload_stressed_speed`, `reload_crouch_empty` |
| Inspection | `inspect`, `mag_check` |

### Reload set (bodycam v0.8 logic)
* **calm / stressed** states — stressed clips are slower, hunched, shaky, glance up, and fumble.
* **tactical** (magazine stowed in the pouch, chambered round kept — no bolt rack), **empty**
  (stow + bolt rack), **speed** (old magazine dropped, fresh one from the pouch, bolt rack).
* `reload_stressed_*` includes a missed insert (magazine bumps the mag well and is retried) and a
  bolt-handle slip with a re-grip.
* magazine visibility is animated with bone scale keys on `Weapon_Mag` / `Weapon_MagB`
  (old magazine stowed/dropped, fresh magazine picked from the pouch, seated into the gun).

### Gameplay events
Every clip carries `events` in `release/clips.json` (`shot` times for firing clips, `mag_release`,
`mag_out`, `mag_stow` / `mag_drop`, `mag_grab`, `mag_seat`, `bolt_pull`, `bolt_release`, `ins_fumble`,
`inspect_*`, `mag_tap`, ...) for syncing sounds, shell casings and prop swaps.

## Pipeline (reproducible)

All tools live in `tools/` (pure Python + Blender `bpy` 4.5, no other deps):

```
python tools/prepare_assets.py     # recompress source GLBs into assets/*_small.glb
python tools/build_rig.py          # import operator + rifle, build OperatorRig armature -> work/rigged_base.blend
python tools/skin.py               # analytic skin weights + armature modifiers -> work/rigged.blend
python tools/bake_all.py           # evaluate every procedural clip at 30 fps -> work/animated.blend (29 Actions)
python tools/export_glb.py         # export release/swat_ak74m_animation_pack.glb (+ release/clips.json)
```

(Under `blender -b --python tools/<script>.py` or with a bpy-enabled Python: `import bpy` first.)

### Module map
* `rig_def.py` — skeleton/anchor constants (joints, gun anchors, grip frames, bone list).
* `rig_solver.py` — FK/IK solver, pose channels (`Rig`, `HandInfo`), no bpy needed for math.
* `pose_kit.py` — `Poser`: body, legs IK, weapon placement / anchoring, gun-part posing
  (`part_in_gun`, `reset_parts`), hands (`hand_on`, `grip_right/left`, finger curls).
* `poses.py` — calibrated stances: low-ready, ADS (eye-referenced), crouch, feet planting.
* `stance.py` — gait generator (`Gait`, `foot_cycle`) with heel-strike/push-off foot pitch.
* `anim_core.py` — easing, tracks, loopable noise, action baking.
* `clips_locomotion.py`, `clips_combat.py`, `clips_reload.py`, `clips_utility.py` — the 29 clips.
* `bake_all.py`, `export_glb.py` — bake + export.

## Known limits
* Geometry QA (`python tools/qa_check.py` with bpy) samples eight times per clip; it is not a
  continuous collision test. ADS holds and the ADS transitions still have rifle/body intersections
  or less than 1 cm clearance, especially around the neck and collar. Review these clips before
  production use. The movement heuristic exempts idle clips and considers rotation as well as
  translation; a stable idle or a recoil pivot need not translate the rifle by 1.5 cm.
* Head overlap is reported separately by the QA tool and does not affect its PASS/FIX flag; it
  should still be visually reviewed, including the intended cheek-to-stock contact.
* Clips are in place (no root motion by design).
* The operator's cloak/torso is a single skinned mesh; some shoulder deformation can look tight in
  extreme arm poses.
* `AK_FreshMag` and magazines' visibility rely on bone scale (0.001 instead of 0) — engines that
  ignore scale animation need the game to toggle the meshes using the event times in `clips.json`.
