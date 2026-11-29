"""Collect matched action interventions around a shared actor on the six training clips."""
import argparse
from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import warp as wp

from collect_phase2_contact_branches import run_branch
from collect_wuji_local_action_pairs import WarmupEnded
from flash_chord.configuration import instantiate_typed
from flash_chord.embodiments.base import Embodiment
from flash_chord.evaluation.harness import apply_evaluation_composition
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.scene.setup import setup_scene
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference
from supermimic_research.artifacts import file_pin
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.strict_json import write_json


def collect(plan_path, out):
    plan = json.loads(plan_path.read_bytes())
    split = json.loads(Path(plan["split"]).read_bytes())
    actor_path = Path(plan["actor_for_collection"]).resolve()
    from compare_sdk_shared_cohort import wait_for_shared
    marker=actor_path.with_name(actor_path.stem.replace("policy_","paired_")+".json")
    wait_for_shared(actor_path.parents[1],marker)
    meta = read_checkpoint_metadata(actor_path)
    config = checkpoint_config(meta)
    if config["env"]["sim"]["_target_"].split(".")[-1] != "Hand12Carton6Config":
        raise ValueError("Wrong contact profile in shared training checkpoint")
    termination = deepcopy(config["env"]["termination"])
    apply_evaluation_composition(config, world_count=1, reset_mode="explicit")
    config["env"]["termination"] = termination
    cfg = OmegaConf.create(config)
    cfg.env.capture_terminal_state=True
    tc = instantiate_typed(cfg.training,TrainingConfig)
    stage = replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.)
    wp.set_device("cpu")
    params, act, key, _ = load_policy_for_inference(str(actor_path),tc,jnp.zeros((1,276)),26,
                                                     deterministic=True,device=jax.devices("cpu")[0])
    def actor(obs):
        output, _ = act(params,jnp.asarray(obs[None]),key)
        return np.asarray(output,dtype=np.float32).ravel()

    pulses = [np.zeros(26,np.float32),np.zeros(26,np.float32)]
    for axis, sign in product(plan["axes"],(-1,1)):
        pulse = np.zeros(26,np.float32)
        pulse[axis] = sign*plan["pulse"]
        pulses.append(pulse)
    out.mkdir(exist_ok=True,parents=True)
    cohort=Path(plan["cohort"])
    for obj, seq, first, last in split["training"]:
        stem=seq.replace("/","_")
        directory=out/stem
        directory.mkdir(exist_ok=True)
        ref,=(cohort/"training"/stem).rglob("data.parquet")
        export=json.loads(ref.with_name("export.json").read_bytes())
        if export["original_sequence"]!=seq or export["phase_scope"]!="training/development":
            raise ValueError("Unexpected dynamics training source")
        ref_path=ref.with_name("reference_inputs.npz")
        with np.load(ref_path) as a:
            truth=np.column_stack([a["object_body_position"][:,0],a["object_body_wxyz"][:,0]])
            near=np.flatnonzero(a["hand_contact_active"].reshape(-1))
        # The fitting library scores object-corner motion using 4x4 ground-truth poses.
        from scipy.spatial.transform import Rotation
        poses=np.tile(np.eye(4),(len(truth),1,1))
        poses[:,:3,:3]=Rotation.from_quat(truth[:,3:],scalar_first=True).as_matrix()
        poses[:,:3,3]=truth[:,:3]
        warm=plan["warm_steps"]
        hi=len(poses)-4
        uniform=np.linspace(warm,hi,plan["uniform_frames"]).round().astype(int)
        extra=np.quantile(near,plan["near_contact_quantiles"]).round().astype(int) if len(near) else []
        frames=np.unique(np.clip(np.r_[uniform,extra],warm,hi)).astype(int).tolist()
        setup=setup_scene(parquet=ref,control_fps=30.,motion_speed=1.,source_frame_playback=True,
            embodiment=instantiate_typed(cfg.embodiment,Embodiment),collision=instantiate_typed(cfg.collision,CollisionPolicy),
            world_count=1,include_support=True,decompose_objects=cfg.scene.decompose_objects,
            object_scale_min=1.,object_scale_max=1.,contact_friction=cfg.scene.contact_friction,
            object_free_joint_damping=cfg.scene.object_free_joint_damping)
        extent=scan_extents_m(ref)
        identity=dict(config=file_pin(plan_path), reference=file_pin(ref_path), actor=file_pin(actor_path),
                      parquet=file_pin(ref), reference_sequence=seq, subject=int(seq.split("/")[0].split("_")[1]),
                      collector=file_pin(__file__), branch=file_pin(Path(__file__).with_name("collect_phase2_contact_branches.py")),
                      initializer=file_pin(Path(__file__).with_name("collect_wuji_local_action_pairs.py")))
        receipt=directory/"inputs.json"
        if receipt.exists():
            old=json.loads(receipt.read_bytes())
            if any(old[k]!=v for k,v in identity.items()):
                raise ValueError("Existing collection differs from requested experiment")
        else:
            old=dict(**identity,frames=[],unreachable=[],seconds=0.,attempted_native_steps=0)
            write_json(receipt,old)
        for frame in frames:
            if frame in old["frames"] or frame in old["unreachable"]:
                continue
            started=monotonic()
            common=None
            rows=[]
            for pulse in pulses:
                try:
                    state, row=run_branch(setup,cfg,stage,extent,obj,frame,None,pulse,None,actor=actor,warm_steps=warm)
                except WarmupEnded:
                    if rows: raise
                    old["unreachable"].append(frame)
                    break
                if common is None:
                    common=state
                else:
                    for k in state: np.testing.assert_array_equal(state[k],common[k])
                rows.append(row)
            if rows:
                for k in rows[0]:
                    np.testing.assert_array_equal(rows[0][k],rows[1][k])
                arrays={k:np.stack([row[k] for row in rows]) for k in rows[0]}
                if not all(np.isfinite(v).all() for v in arrays.values()):
                    raise ValueError(f"Nonfinite dynamics sample at {seq} {frame}")
                np.savez_compressed(directory/f"frame_{frame:04d}.npz",**arrays,**common,source_future=poses[frame+1:frame+4])
                old["frames"].append(frame)
                old["attempted_native_steps"]+=int(arrays["valid"].sum())+warm*len(rows)
            old["seconds"]+=monotonic()-started
            write_json(receipt,old)
            print(seq,frame,len(rows),round(monotonic()-started,2),flush=True)
        if set(frames)!=set(old["frames"])|set(old["unreachable"]):
            raise ValueError("Incomplete source collection")
        write_json(directory/"completed.json",dict(inputs=file_pin(receipt),planned_frames=frames))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    collect(a.plan.resolve(),a.out.resolve())
