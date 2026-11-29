"""Verify the frozen six-plus-three inputs and run the shared FlashSAC baseline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def run(args):
    plan = json.loads(args.plan.read_bytes())
    split_path = Path(plan["split"])
    if file_pin(split_path)["sha256"] != plan["split_sha256"]:
        raise ValueError("Source split changed")
    split = json.loads(split_path.read_bytes())
    paths = []
    for role in ("training","heldout"):
        for obj, seq, first, last in split[role]:
            folder = args.cohort / role / seq.replace("/", "_")
            manifest, = folder.glob("flash/assets/human_motion_data/*/processed/*/*/export.json")
            export = json.loads(manifest.read_bytes())
            if (export["original_sequence"], export["object_id"], export["frame_range"], export["finger_retargeter"]) != (seq,obj,[first,last],"wuji_sdk"):
                raise ValueError(f"Invalid reference {manifest}")
            if (export["phase_scope"]=="frozen_heldout_evaluation") != (role=="heldout"):
                raise ValueError(f"Incorrect reference role {manifest}")
            verification = folder / "loader.json"
            if args.mode == "materialize":
                from materialize_hocap_flashchord import materialize
                import warp as wp
                wp.set_device("cpu")
                start = time.monotonic()
                receipt = materialize(manifest)
                write_json(verification, dict(**receipt, manifest=file_pin(manifest), seconds=time.monotonic()-start))
                print(role, seq, receipt["frames"], flush=True)
            verified = json.loads(verification.read_bytes())
            parquet = manifest.with_name("data.parquet")
            if (verified["manifest"]["sha256"] != file_pin(manifest)["sha256"] or
                    verified["parquet"]["sha256"] != file_pin(parquet)["sha256"]):
                raise ValueError(f"Verification mismatch {parquet}")
            if role == "training":
                paths.append(parquet.resolve())
    if args.mode == "materialize":
        return
    template = json.loads(Path("runs/s9_sdk_training_pair_v1/plan.json").read_bytes())["training_template"]
    cmd = [sys.executable, "-u", "tools/run_wuji_multiref_flashsac.py", args.mode, *template[4:]]
    cmd.remove("--evaluation-adaptation")
    index = cmd.index("--parquet")
    del cmd[index:index+2]
    for p in paths:
        cmd.extend(["--parquet",str(p)])
    for option, value in {"--out":args.out, "--worlds-per-reference":plan["shared_worlds_per_reference"],
                         "--steps":plan["shared_native_steps"], "--curriculum-horizon-steps":plan["shared_native_steps"],
                         "--checkpoint-every":plan["shared_checkpoints_every"]}.items():
        cmd[cmd.index(option)+1] = str(value)
    target = next(i for i,s in enumerate(cmd) if s.startswith("sim._target_="))
    cmd[target] = "sim._target_=" + plan["contact_profile"]
    if args.resume_pair:
        pair=json.loads(args.resume_pair.read_bytes())
        steps=pair["environment_steps"]
        folder=args.resume_pair.parent
        initial=cmd.index("--shared-initial-state")
        del cmd[initial:initial+2]
        cmd.extend(["--resume-state",str(folder/f"state_{steps}.safetensors"),
                    "--resume-replay",str(folder/f"replay_{steps}.safetensors")])
        if args.recovery_interval:
            cmd[cmd.index("--checkpoint-every")+1]=str(args.recovery_interval)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.out.with_suffix(".command.json"), dict(command=cmd, plan=file_pin(args.plan), split=file_pin(split_path)))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["materialize","contract","train"])
    p.add_argument("--cohort",type=Path,default=Path("runs/sdk_shared_cohort_v1"))
    p.add_argument("--plan",type=Path,default=Path("configs/sdk_shared_pick_place_budget.json"))
    p.add_argument("--out",type=Path)
    p.add_argument("--resume-pair",type=Path)
    p.add_argument("--recovery-interval",type=int)
    args=p.parse_args()
    if args.mode != "materialize" and not args.out:
        p.error("GPU jobs require a new output path")
    run(args)
