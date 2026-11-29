"""Build complete, role-separated motion references from the frozen SDK cohort."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from prepare_hocap_flashchord import prepare
from fit_hocap_wrist_table_clearance import desired_gaps
from supermimic_research.artifacts import file_pin
from supermimic_research.ego import hocap_carton_control as control
from supermimic_research.ego.wuji_sdk_retarget import apply_hand2_reference
from supermimic_research.strict_json import write_json


def checked(path, pin):
    value = file_pin(path)
    if value["sha256"] != pin["sha256"] or value["bytes"] != pin["bytes"]:
        raise ValueError(f"Unexpected source bytes for {path}")
    return value


def build(split_path, data, output, clear_table):
    split = json.loads(split_path.read_bytes())
    sdk = json.loads((data / "sdk.json").read_bytes())
    split_pin = checked(split_path, sdk["split"])
    records = {(r["role"], r["object"], r["sequence"]): r for r in sdk["references"]}
    outputs = []
    for role in ("training", "heldout"):
        for obj, sequence, first, last in split[role]:
            stem = sequence.replace("/", "_")
            stage = data / "staged" / role / stem
            dest = output / role / stem
            dest.mkdir(parents=True, exist_ok=True)
            receipt = dest / "prepared.json"
            if receipt.exists():
                saved = json.loads(receipt.read_bytes())
                if bool(saved.get("table_clearance")) != clear_table:
                    raise ValueError("Output directory uses another wrist projection")
                checked(split_path, saved["split"])
                checked(saved["export"]["path"], saved["export"])
                outputs.append(saved)
                continue
            original = stage / "report.json"
            source = json.loads(original.read_bytes())
            assert (source["sequence"], source["object_id"], source["frames"]) == (sequence, obj, [first,last])
            mesh_path = data / "source/models" / obj / "cleaned_mesh_10000.obj"
            source["geometry"]["source"] = checked(mesh_path, source["geometry"]["source"])
            source["geometry"]["hull"] = checked(stage / "carton_collision.obj", source["geometry"]["hull"])
            source["source_poses"] = checked(stage / "source_carton.npz", source["source_poses"])
            source.update(role=role, source_report_original=file_pin(original))
            source_path = dest / "source.json"
            write_json(source_path, source)
            angles = data / "references" / role / f"{stem}_{obj}.npz"
            angle_pin = checked(angles, records[role,obj,sequence]["reference"])
            with np.load(source["source_poses"]["path"]) as a, np.load(angles) as b:
                hand, pose = a["world_right_hand21"], a["world_from_carton"]
                np.testing.assert_array_equal(a["frames"], b["frames"])
                np.testing.assert_allclose(hand, b["world_right_hand21"], atol=1e-9, rtol=0)
                raw = b["sdk_finger_q"]
            hull = trimesh.load_mesh(mesh_path, process=False).convex_hull
            height = float((hull.vertices @ pose[0,:3,:3].T + pose[0,:3,3])[:,2].min())
            model, wrists = control.create_scene(hand, pose[0], hull, .15, .7, np.array([0.,0.,1.]), height, 1/1200)
            fingers, tips, clipped = apply_hand2_reference(model, wrists, raw)
            clearance = None
            if clear_table:
                gaps, normal = desired_gaps(model, wrists, fingers)
                correction = np.maximum(.0005 - gaps, 0.)
                # Taper each necessary lift into its neighbours at up to 5 mm per frame.
                for i in range(1,len(correction)):
                    correction[i] = max(correction[i], correction[i-1] - .005)
                for i in range(len(correction)-2,-1,-1):
                    correction[i] = max(correction[i], correction[i+1] - .005)
                wrists[:,:3,3] += correction[:,None] * normal
                fingers, tips, clipped = apply_hand2_reference(model, wrists, raw)
                verified, _ = desired_gaps(model, wrists, fingers)
                if verified.min() < .0005 - 1e-6:
                    raise ValueError("Projected hand reference still intersects the table")
                clearance = dict(original_minimum_mm=float(gaps.min()*1000),
                                 peak_correction_mm=float(correction.max()*1000),
                                 initial_correction_mm=float(correction[0]*1000),
                                 corrected_frames=int(np.count_nonzero(correction)),
                                 corrected_minimum_mm=float(verified.min()*1000))
                np.savez_compressed(dest/"wrist_clearance.npz",raw_gaps_m=gaps,correction_m=correction)
            model_path, trace = dest / "kinematics.mjb", dest / "reference.npz"
            mujoco.mj_saveModel(model, str(model_path), None)
            np.savez_compressed(trace, target_wrist=wrists, target_finger_q=fingers,
                                ik_tip_targets=hand[:,control.TIPS], ik_tips=tips)
            direct = dest / "kinematics.json"
            write_json(direct, dict(source_report=file_pin(source_path), mjb=file_pin(model_path), trace=file_pin(trace),
                       sdk=dict(angles=angle_pin, clipped=clipped), gravity_m_s2=model.opt.gravity.tolist(),
                       table=dict(unit_normal=[0.,0.,1.], z_intercept_m=height, basis="lowest source collision vertex at first frame"),
                       object_hypotheses=dict(mass_kg=.15, measured=False, inertia_from_uniform_convex_solid=True)))
            motion = prepare(source_path, direct, dest / "flash")
            manifest = motion / "export.json"
            if role == "heldout":
                export = json.loads(manifest.read_bytes())
                export.update(phase_scope="frozen_heldout_evaluation", frozen_recipe=split_pin)
                write_json(manifest, export)
            saved = dict(sequence=sequence, object=obj, role=role, split=split_pin, export=file_pin(manifest),
                         table_height_m=height, clipped_entries=clipped, table_clearance=clearance)
            write_json(receipt, saved)
            outputs.append(saved)
            print(role, sequence, obj, len(hand), flush=True)
    write_json(output / "prepared.json", outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear-table",action="store_true")
    for name in ("split_path","data","output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.split_path.resolve(), args.data.resolve(), args.output.resolve(), args.clear_table)
