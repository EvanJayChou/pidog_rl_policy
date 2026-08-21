#!/usr/bin/env python3
"""
Validates urdf/pidog.urdf in MuJoCo.

Beyond "does the XML parse", this:
  1. loads the model and checks link / joint / DOF counts against the real robot
  2. checks every joint's limits against the values derive_joint_limits.py derived
  3. drives each leg to a pose produced by pidog.py's own IK and confirms, via
     MuJoCo's forward kinematics, that the foot lands where the IK asked --
     i.e. that the URDF really is the same kinematic machine as pidog.py
  4. renders a bent-leg pose to a PNG for eyeball confirmation

Run:  python urdf_description/validate_urdf.py
"""

import math
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive_joint_limits import coord2polar, LEG, FOOT  # noqa: E402

URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "urdf", "pidog.urdf")
OUT_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "urdf", "pidog_pose.png")

LEG_NAMES = ["fl", "fr", "hl", "hr"]
EXPECTED_JOINTS = (
    [f"{n}_{j}" for n in LEG_NAMES for j in ("hip_joint", "knee_joint")]
    + ["head_yaw_joint", "head_roll_joint", "head_pitch_joint", "tail_joint"]
)
EXPECTED_LIMITS_DEG = {
    **{f"{n}_hip_joint": (-90, 90) for n in LEG_NAMES},
    **{f"{n}_knee_joint": (-90, 90) for n in LEG_NAMES},
    "head_yaw_joint": (-90, 90),
    "head_roll_joint": (-70, 70),
    "head_pitch_joint": (-45, 30),
    "tail_joint": (-90, 90),
}

failures = []


def check(ok, msg):
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)


def body_id(model, name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert bid >= 0, f"body {name!r} not in the compiled model"
    return bid


def foot_geom_id(model, leg):
    """MuJoCo welds fixed-joint children into their parent, so `{leg}_foot_link`
    is not a body in the compiled model -- its sphere geom is carried by
    `{leg}_lower_link`. That geom's xpos is MuJoCo's own FK of the contact
    point, which is what we want to compare against the IK target.
    """
    bid = body_id(model, f"{leg}_lower_link")
    ids = [g for g in range(model.ngeom)
           if model.geom_bodyid[g] == bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    assert len(ids) == 1, f"expected exactly 1 foot sphere on {leg}_lower_link, found {len(ids)}"
    return ids[0]


def main():
    print("=" * 72)
    print("1. LOAD")
    print("=" * 72)
    model = mujoco.MjModel.from_xml_path(os.path.normpath(URDF))
    data = mujoco.MjData(model)
    print(f"  loaded {os.path.normpath(URDF)}")
    print(f"  nbody = {model.nbody} (incl. world), njnt = {model.njnt}, nq = {model.nq}, nv = {model.nv}")

    check(model.njnt == 12, "12 joints == 12 physical servos")
    check(model.nv == 12, "12 DOF (no free base; fixed root for kinematic checking)")
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    check(sorted(names) == sorted(EXPECTED_JOINTS),
          f"joint names match expected set (got {len(names)})")
    check(all(model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE for i in range(model.njnt)),
          "every joint is a hinge (revolute)")

    print("\n" + "=" * 72)
    print("2. JOINT LIMITS")
    print("=" * 72)
    for name, (lo_deg, hi_deg) in EXPECTED_LIMITS_DEG.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = model.jnt_range[jid]
        ok = (abs(lo - math.radians(lo_deg)) < 1e-3
              and abs(hi - math.radians(hi_deg)) < 1e-3
              and bool(model.jnt_limited[jid]))
        check(ok, f"{name:<18} = [{math.degrees(lo):7.2f}, {math.degrees(hi):7.2f}] deg "
                  f"(expect [{lo_deg}, {hi_deg}])")

    print("\n" + "=" * 72)
    print("3. FK CROSS-CHECK AGAINST pidog.py IK  (the real test)")
    print("=" * 72)
    print("  For each leg: pick a foot target, solve it with pidog.py's own IK,")
    print("  push the resulting angles into MuJoCo, and read the foot back out.\n")

    # (y_rearward, z_down) foot targets relative to that leg's hip, mm.
    targets = {"fl": (-10.0, 95.0), "fr": (-10.0, 95.0), "hl": (20.0, 90.0), "hr": (20.0, 90.0)}

    print(f"  {'leg':>4} | {'hip q':>8} {'knee q':>8} | {'want x,z (mm)':>20} | "
          f"{'got x,z (mm)':>20} | {'err mm':>9}")
    print("  " + "-" * 78)

    worst = 0.0
    for leg, (ty, tz) in targets.items():
        alpha, beta = coord2polar(ty, tz)
        q_hip, q_knee = math.radians(alpha), math.radians(beta - 90.0)

        data.qpos[:] = 0
        for jname, q in ((f"{leg}_hip_joint", q_hip), (f"{leg}_knee_joint", q_knee)):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            data.qpos[model.jnt_qposadr[jid]] = q
        mujoco.mj_forward(model, data)

        # the upper_link body frame sits exactly at the hip joint
        rel = (data.geom_xpos[foot_geom_id(model, leg)]
               - data.xpos[body_id(model, f"{leg}_upper_link")]) * 1000.0  # m -> mm

        # URDF axes are x-forward, z-up; the IK frame is y-rearward, z-down.
        want = np.array([-ty, -tz])
        got = np.array([rel[0], rel[2]])
        err = float(np.linalg.norm(got - want))
        worst = max(worst, err)
        print(f"  {leg:>4} | {math.degrees(q_hip):8.2f} {math.degrees(q_knee):8.2f} | "
              f"{want[0]:9.2f},{want[1]:9.2f} | {got[0]:9.2f},{got[1]:9.2f} | {err:9.2e}")

    check(worst < 1e-3, f"MuJoCo FK reproduces pidog.py IK (worst error {worst:.2e} mm)")

    # The hip joint must not displace the foot laterally: the legs are strictly
    # sagittal, there is no abduction DOF on the real hardware.
    data.qpos[:] = 0
    for leg in LEG_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_hip_joint")
        data.qpos[model.jnt_qposadr[jid]] = 0.7
    mujoco.mj_forward(model, data)
    lateral = []
    for leg in LEG_NAMES:
        lateral.append(abs(data.geom_xpos[foot_geom_id(model, leg)][1]
                           - data.xpos[body_id(model, f"{leg}_upper_link")][1]))
    check(max(lateral) < 1e-9, "legs stay strictly sagittal under hip motion (no abduction)")

    # Positive hip angle must swing the foot REARWARD (-x), per walk.py.
    data.qpos[:] = 0
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "fl_hip_joint")
    data.qpos[model.jnt_qposadr[jid]] = 0.5
    mujoco.mj_forward(model, data)
    hip_body = body_id(model, "fl_upper_link")
    knee_body = body_id(model, "fl_lower_link")
    dx = data.xpos[knee_body][0] - data.xpos[hip_body][0]
    check(dx < 0, f"+hip angle swings the thigh rearward (knee dx = {dx*1000:.2f} mm)")

    print("\n" + "=" * 72)
    print("4. MASS PROPERTIES  (all ESTIMATED -- see MEASUREMENTS.md)")
    print("=" * 72)
    # Read masses from the URDF itself: MuJoCo welds the root body to the world
    # and drops its inertia, so `base_link` is absent from the compiled model and
    # model.body_mass.sum() would under-report the robot by the whole chassis.
    import xml.etree.ElementTree as ET
    tree = ET.parse(os.path.normpath(URDF))
    urdf_masses = {
        link.get("name"): float(link.find("inertial/mass").get("value"))
        for link in tree.getroot().findall("link")
        if link.find("inertial/mass") is not None
    }
    total = sum(urdf_masses.values())
    print(f"  total mass = {total*1000:.1f} g  (from the URDF; MuJoCo's compiled")
    print(f"  model omits base_link, which is welded to the world here)")
    for bname in ["base_link", "fl_upper_link", "fl_lower_link", "head_link", "tail_link"]:
        line = f"  {bname:<16} m = {urdf_masses[bname]*1000:6.1f} g"
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            com = model.body_ipos[bid] * 1000.0
            line += (f"   COM in link frame = ({com[0]:6.1f}, {com[1]:5.1f}, "
                     f"{com[2]:6.1f}) mm")
        print(line)
    # Every leg segment's COM must sit along the segment, not at its pivot.
    off = [abs(model.body_ipos[body_id(model, f"{leg}_{seg}")][2])
           for leg in LEG_NAMES for seg in ("upper_link", "lower_link")]
    check(min(off) > 1e-4, "leg-segment COMs are offset from their pivots (inertial origin set)")
    check(0.1 < total < 2.0, f"total mass {total*1000:.0f} g is in a plausible band for this robot")

    print("\n" + "=" * 72)
    print("5. RENDER")
    print("=" * 72)
    stand = {}
    for leg, (ty, tz) in {"fl": (-10.0, 95.0), "fr": (-10.0, 95.0),
                          "hl": (20.0, 90.0), "hr": (20.0, 90.0)}.items():
        alpha, beta = coord2polar(ty, tz)
        stand[f"{leg}_hip_joint"] = math.radians(alpha)
        stand[f"{leg}_knee_joint"] = math.radians(beta - 90.0)
    data.qpos[:] = 0
    for jname, q in stand.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        data.qpos[model.jnt_qposadr[jid]] = q
    mujoco.mj_forward(model, data)

    try:
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            cam.distance = 0.55
            cam.azimuth = 135
            cam.elevation = -20
            cam.lookat[:] = [0.0, 0.0, -0.05]
            renderer.update_scene(data, cam)
            pixels = renderer.render()
        try:
            from PIL import Image
            Image.fromarray(pixels).save(os.path.normpath(OUT_PNG))
        except ImportError:
            import struct
            import zlib

            def png(path, arr):
                h, w, _ = arr.shape
                raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

                def chunk(t, d):
                    c = t + d
                    return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c))
                with open(path, "wb") as f:
                    f.write(b"\x89PNG\r\n\x1a\n")
                    f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
                    f.write(chunk(b"IDAT", zlib.compress(raw)))
                    f.write(chunk(b"IEND", b""))
            png(os.path.normpath(OUT_PNG), np.ascontiguousarray(pixels))
        print(f"  wrote {os.path.normpath(OUT_PNG)}")
        check(True, "rendered the standing pose")
    except Exception as exc:  # noqa: BLE001 - rendering needs a GL context
        print(f"  [SKIP] render unavailable in this environment: {exc}")

    print("\n" + "=" * 72)
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
