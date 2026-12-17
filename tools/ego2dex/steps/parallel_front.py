# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Overlap GPU preprocessing with Panda geometry in fresh registered-hand runs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


def frontend(root, params):
    from steps import hand_mask, inpaint

    for name, module, args in zip(("03_mask", "04_inpaint"), (hand_mask, inpaint), params):
        begin = time.time()
        t = time.monotonic()
        module.run(SimpleNamespace(**args))
        record = dict(start_unix=begin, end_unix=time.time(), elapsed_s=time.monotonic() - t, status="complete")
        (root / (name + ".time.json")).write_text(json.dumps(record))
        print("FRONT_TIME", name, record["elapsed_s"], flush=True)


def run(shared, modules, panda, early_hand=None):
    from steps.loader import discover_episodes
    from steps.inpaint import unwrap
    import simplejpeg
    import zarr

    a, root = shared.args, shared.root
    from steps.hands.registry import NAMES

    supported_hands = NAMES + ("sharpa",)
    if not (
        getattr(a, "parallel_front", False)
        and shared.mode == "off"
        and a.robot_type == "panda"
        and a.end_effector in supported_hands
        and a.joint_pose
        and len(modules) == 4
        and a.hand_depth_mode == "alpha"
        and not any(root.iterdir())
    ):
        return False
    names = [Path(s).name for s in discover_episodes(a.input_dir)]
    selected = a.episodes or names
    if len(selected) != 1 or selected[0] not in names:
        return False
    ep = selected[0]
    store = zarr.open_group(str(Path(a.input_dir) / ep), mode="r")
    first = simplejpeg.decode_jpeg(unwrap(store["images.front_1"][0]), colorspace="RGB")
    if first is None or any(x % 2 for x in first.shape[:2]):
        return False
    shape = first.shape[:2]
    for name, module, params in modules[:2]:
        with shared.stage(name):
            module.run(params)
    if not (root / "02_align" / (ep + ".npz")).is_file():
        raise ValueError("Alignment missing for " + ep)
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "steps.parallel_front",
        str(root),
        json.dumps([vars(item[2]) for item in modules[2:]]),
    ]
    env = os.environ.copy()
    tool_dir = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (tool_dir, env.get("PYTHONPATH"))))
    proc = subprocess.Popen(cmd, env=env)
    print("PARALLEL_FRONT_STARTED", ep, proc.pid, shape, flush=True)
    joined = False

    def join():
        nonlocal joined
        if joined:
            return
        import cv2
        from steps.shared_cache import validate_front

        with shared.stage("frontend_join"):
            rc = proc.wait()
            if rc:
                raise subprocess.CalledProcessError(rc, cmd)
            for name in ("03_mask", "04_inpaint"):
                shared.metrics["stages"][name] = json.loads((root / (name + ".time.json")).read_text())
            validate_front(root, [ep])
            cap = cv2.VideoCapture(str(root / "04_inpaint" / ep / "bg.mp4"))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame.shape[:2] != shape:
                raise ValueError("RGB and inpainted dimensions differ")
            joined = True

    options = panda[2]
    options.parallel_shape = shape
    options.before_render = join
    try:
        with shared.stage("06_retarget"):
            panda[1].run(options)
        rows = json.loads((root / "06_retarget/summary.json").read_text())
        if (
            len(rows) != 1
            or rows[0]["episode"] != ep
            or not (
                rows[0].get("output")
                or rows[0].get("status") == "recovery_deferred"
                or rows[0].get("error", "").startswith(ep + ": joint-pose recovery exhausted all candidates")
            )
        ):
            raise RuntimeError(f"Unexpected Panda result: {rows}")
        if early_hand is not None and not joined and rows[0].get("status") == "recovery_deferred":
            from steps.front_barrier import hand_scope

            # Rotation stabilization sets up links before ProPainter creates its folder.
            for name in ("03_mask", "04_inpaint"):
                (root / name).mkdir(exist_ok=True)
            shared.metrics["overlap_hand"] = True
            print("HAND_OVERLAP_STARTED", ep, flush=True)
            with hand_scope(shape, join):
                early_hand()
        join()
        shared.metrics["parallel_front"] = True
        shared.save()
        return True
    finally:
        del options.before_render, options.parallel_shape
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    frontend(Path(sys.argv[1]), json.loads(sys.argv[2]))
