"""Developer-only matched actor corrections at S1 lifting, holding and lowering poses."""
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
import json
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import warp as wp

from collect_wuji_local_action_pairs import initialize
from collect_phase2_contact_branches import contact_variant
from run_phase2_online_development import model_choices,corner_error,step
from flash_chord.configuration import instantiate_typed
from flash_chord.embodiments.base import Embodiment
from flash_chord.evaluation.harness import apply_evaluation_composition
from flash_chord.lifecycle.curriculum import FixedCurriculum
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.scene.setup import setup_scene
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.runtime.flash_quality import SolverRecorder
from supermimic_research.strict_json import write_json


def main():
    wp.set_device("cpu")
    source=json.loads(Path("runs/phase2_branches_s1_contact6_v1/inputs.json").read_bytes())
    parquet=verify_file_pin(source["parquet"])
    with np.load(verify_file_pin(source["trace"])) as z:
        snapshot={k:z[k] for k in ("sim_wrist","sim_qpos","world_from_carton_sim")}
        truth=z["world_from_carton_source"]
    with np.load(verify_file_pin(source["reference"])) as r:
        ref=np.column_stack([r["robot_root_position"],r["robot_root_wxyz"],r["robot_joint_positions"],
                             r["object_body_position"][:,0],r["object_body_wxyz"][:,0]])
    plan=json.loads(Path("configs/phase2_final_comparison.json").read_bytes())
    local=json.loads(Path(plan["local_protocol"]).read_bytes())
    actor_path=Path(plan["shared_actor"])
    assert file_pin(actor_path)["sha256"]==plan["shared_actor_sha256"]
    meta=read_checkpoint_metadata(actor_path)
    config=checkpoint_config(meta)
    term=config["env"]["termination"]
    apply_evaluation_composition(config,world_count=1,reset_mode="explicit")
    config["env"]["termination"]=term
    cfg=OmegaConf.create(config)
    cfg.env.capture_terminal_state=True
    tc=instantiate_typed(cfg.training,TrainingConfig)
    stage=replace(instantiate_typed(cfg.curriculum,FixedCurriculum).stages[int(meta["curriculum_stage"])],voc_scale=0.)
    setup=setup_scene(parquet=parquet,control_fps=30.,motion_speed=1.,source_frame_playback=True,
        embodiment=instantiate_typed(cfg.embodiment,Embodiment),collision=instantiate_typed(cfg.collision,CollisionPolicy),
        world_count=1,include_support=True,decompose_objects=cfg.scene.decompose_objects,object_scale_min=1.,object_scale_max=1.,
        contact_friction=cfg.scene.contact_friction,object_free_joint_damping=cfg.scene.object_free_joint_damping)
    extent=scan_extents_m(parquet)
    mesh=next(p for p in parquet.parents if p.name=="assets")/"object_assets/hocap/G04_2/visual.obj"
    xyz=np.array([s.split()[1:4] for s in mesh.read_text().splitlines() if s.startswith("v ")],float)
    corners=np.array(list(product(*zip(xyz.min(0),xyz.max(0)))))
    models=[]
    for seed in local["seeds"]:
        with np.load(Path(plan["models"])/f"priv0_w512_seed{seed}.npz") as model:
            models.append(dict(model))
    actor,act,key,_=load_policy_for_inference(str(actor_path),tc,jnp.zeros((1,276)),26,
        deterministic=True,device=jax.devices("cpu")[0])
    rows=[]
    for frame in (48,70,94):
        common=None
        measured=[]
        for j in range(14):
            env,_,start=initialize(setup,frame,snapshot,cfg,stage,extent,
                                 configure_before_reset=partial(contact_variant,ms=6))
            if common is None:
                common=start
                output,_=act(actor,jnp.asarray(start["obs0"][None]),key)
                paths=np.tile(np.asarray(output,np.float32).ravel(),(13,3,1))
                for idx,(axis,sign) in enumerate(product(local["axes"],(-1,1)),1):
                    paths[idx,0,axis]+=sign*local["pulse"]
                # The environment observation buffer precedes the kinematic seed.
                # Publish its recomputed observation before ensemble inference.
                env.observation.assign(start["obs0"][:-3].astype("f4").reshape(env.observation.shape))
                early,estimated=model_choices(models,env,paths,ref,extent,frame,corners,truth[frame+1:frame+4])
                selection=int(np.lexsort((np.arange(13),estimated,early))[0])
            else:
                for k in common:
                    np.testing.assert_array_equal(common[k],start[k])
            path=paths[j if j<13 else 0]
            recorder=SolverRecorder(env)
            poses=[]
            try:
                for h,action in enumerate(path):
                    ended=step(env,action,frame+h)
                    v=env.state_0.body_q.numpy()[recorder.obj_id]
                    poses.append(np.r_[v[:3],v[6],v[3:6]])
                    if ended:break
            finally:
                recorder.close()
            ct=np.asarray(recorder.samples)
            measured.append(dict(failed=bool(ended),intervals=len(poses),
                cost_mm2=float(corner_error(np.array(poses)[None],truth[frame+1:frame+1+len(poses)],corners)[0]),
                mean_hand_normal_N=ct[:,0].mean(),mean_table_normal_N=ct[:,1].mean(),
                peak_box_penetration_mm=1000*ct[:,3].max(),peak_self_penetration_mm=1000*ct[:,4].max(),
                max_joint_excursion_deg=np.rad2deg(ct[:,5].max())))
        assert measured[0]==measured.pop()
        oracle=min(range(13),key=lambda i:(measured[i]["failed"],measured[i]["cost_mm2"]))
        rows.append(dict(frame=frame,initial_contact=common["initial_contact"].tolist(),
                         model_choice=selection,native_choice=oracle,candidates=measured))
    write_json(Path("runs/phase2_final_comparison_v1/development_loaded_actor.json"),dict(rows=rows,actor=file_pin(actor_path),
        script=file_pin(__file__),scope="Matched developer-only resets from S1 offline grasp poses, velocities zeroed and one native warm-up substep. First action perturbed, following two held at the original actor output. All candidates and a repeated neutral integrated without object aid."))


if __name__=="__main__":
    main()
