"""Verify the main branch's frozen G2 or whiteboard experiments in a new directory."""

import argparse
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path, PureWindowsPath

import numpy as np

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def check(case: str, legacy_root: Path, output: Path, *, profile="legacy", contact_window=None, contact_cone=None) -> None:
    if profile == "warp311" and not case.startswith("wipe"):
        raise ValueError("The warp311 compatibility profile is for the FlashCHORD whiteboard cases")
    if contact_window is not None and (case != "wipe-corrected" or not 0 <= contact_window[0] < contact_window[1]):
        raise ValueError("Contact windows require increasing, zero-based intervals in the corrected replay")
    if contact_cone is not None and (case != "wipe-corrected" or profile != "warp311"):
        raise ValueError("The contact cone comparison uses the corrected Warp 3.11 replay")
    original = legacy_root.resolve(strict=True)
    expected = original / "runs/contact_timestep_closeout_v1"
    output = output.resolve()
    if output.is_relative_to(original):
        raise ValueError("Write migration regression results outside the legacy worktree")
    pins = json.loads((expected / "frozen_inputs.json").read_bytes())
    for name, digest in pins.items():
        source = original.joinpath(*PureWindowsPath(name).parts)
        if file_pin(source)["sha256"] != digest:
            raise ValueError(f"Frozen input changed: {source}")

    # The legacy evaluators read several paths relative to their original checkout.
    upgraded = profile == "warp311"
    compatibility = nullcontext()
    if upgraded:
        from supermimic_research.runtime.flash_newton15 import legacy_dof_targets

        compatibility = legacy_dof_targets()
    previous = Path.cwd()
    output.mkdir(parents=True, exist_ok=False)
    try:
        os.chdir(original)
        with compatibility:
            _check(case, output, expected, upgraded, contact_window, contact_cone)
    finally:
        os.chdir(previous)


def _check(case, output, expected, upgraded, contact_window, contact_cone):
    trace = None
    factory = None
    comparison = {}
    try:
        if case == "g2":
            import replay_g2_timestep as replay

            prefix = "coffee"
        else:
            import warp as wp

            import replay_wipe_timestep as replay

            wp.set_device("cpu")
            prefix = "wipe"
            if case == "wipe-bridge":
                from supermimic_research.runtime.newton_solver_replay import SolverTrace

                trace = SolverTrace()
                factory = replay.rebuilt

                def observed_factory(*args, **kwargs):
                    env = factory(*args, **kwargs)
                    trace.attach(env)
                    return env

                replay.rebuilt = observed_factory
        replay.OUT = output
        overrides = {"expect_exact": False, "contact_capacity": 4096} if upgraded else {}
        if case == "wipe-corrected":
            if contact_cone is not None:
                overrides["contact_cone"] = contact_cone
            if contact_window is not None:
                from supermimic_research.runtime.whiteboard_contacts import WhiteboardContactRecorder

                overrides["recorder_factory"] = partial(WhiteboardContactRecorder, window=contact_window, output=output)
            result = replay.run_corrected(**overrides)
            if upgraded:
                comparison["corrected"] = result
                _write_comparison(output, comparison)
            return
        for factor in ((1,) if trace else (1, 2)):
            replay.run(factor, **overrides)
            stem = f"{prefix}_{factor}"
            before = json.loads((expected / f"{stem}.json").read_bytes())
            after = json.loads((output / f"{stem}.json").read_bytes())
            if not upgraded and after != before:
                changed = [key for key in set(before) | set(after) if before.get(key) != after.get(key)]
                raise ValueError(f"{stem} differs from archived metrics: {sorted(changed)}")
            with np.load(expected / f"{stem}.npz", allow_pickle=False) as a, np.load(
                output / f"{stem}.npz", allow_pickle=False
            ) as b:
                if set(a.files) != set(b.files):
                    raise ValueError(f"{stem} has a different signal layout")
                if upgraded:
                    np.testing.assert_array_equal(a["source_pose"], b["source_pose"])
                    error = np.linalg.norm(a["obj"][:, :3] - b["obj"][:, :3], axis=-1) * 1000
                    comparison[stem] = dict(
                        original=before, migrated=after, object_delta_max_mm=float(error.max()),
                        object_delta_rms_mm=float(np.sqrt(np.mean(error**2))),
                    )
                else:
                    for field in a.files:
                        np.testing.assert_array_equal(a[field], b[field], err_msg=f"{stem}/{field}")
        if trace is not None:
            trace.detach()
            result = trace.verify_roundtrip("whiteboard_eraser_1_floating_base")
            write_json(output / "bridge.json", result)
    finally:
        if trace is not None:
            trace.detach()
            replay.rebuilt = factory
    if upgraded:
        _write_comparison(output, comparison)
    else:
        print(f"{case}: matches the saved metrics and signals exactly")


def _write_comparison(output, cases):
    write_json(output / "warp311.json", dict(
        packages={name: version(name) for name in ("newton", "mujoco", "mujoco-warp", "warp-lang")},
        requested_contact_capacity=4096, cases=cases,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("g2", "wipe", "wipe-bridge", "wipe-corrected"))
    parser.add_argument("--physics-profile", choices=("legacy", "warp311"), default="legacy")
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contact-window", type=int, nargs=2, metavar=("START", "STOP"),
                        help="Record every solver step in the half-open interval of the corrected replay")
    parser.add_argument("--contact-cone", choices=("pyramidal", "elliptic"),
                        help="Choose a friction cone for the Warp 3.11 corrected replay")
    arguments = parser.parse_args()
    check(arguments.case, arguments.legacy_root, arguments.out, profile=arguments.physics_profile,
          contact_window=arguments.contact_window, contact_cone=arguments.contact_cone)
