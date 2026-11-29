"""Verify the main branch's frozen G2 or whiteboard experiments in a new directory."""

import argparse
import json
import os
from pathlib import Path, PureWindowsPath

import numpy as np

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def check(case: str, legacy_root: Path, output: Path) -> None:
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
    previous = Path.cwd()
    output.mkdir(parents=True, exist_ok=False)
    trace = None
    factory = None
    try:
        os.chdir(original)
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
        for factor in ((1,) if trace else (1, 2)):
            replay.run(factor)
            stem = f"{prefix}_{factor}"
            before = json.loads((expected / f"{stem}.json").read_bytes())
            after = json.loads((output / f"{stem}.json").read_bytes())
            if after != before:
                changed = [key for key in set(before) | set(after) if before.get(key) != after.get(key)]
                raise ValueError(f"{stem} differs from archived metrics: {sorted(changed)}")
            with np.load(expected / f"{stem}.npz", allow_pickle=False) as a, np.load(
                output / f"{stem}.npz", allow_pickle=False
            ) as b:
                if set(a.files) != set(b.files):
                    raise ValueError(f"{stem} has a different signal layout")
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
        os.chdir(previous)
    print(f"{case}: matches the saved metrics and signals exactly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("g2", "wipe", "wipe-bridge"))
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    check(arguments.case, arguments.legacy_root, arguments.out)
