"""Matched cold and actor-only warm training on the default SDK cocoa-can reference (WSL)."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

import jax
import numpy as np
from omegaconf import OmegaConf
from flash_chord.configuration import instantiate_typed
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.flash_sac.checkpoint import load_actor_checkpoint,save_actor_checkpoint
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import create_actor_template
from heldout_teacher_health import inspect_actor
from run_phase2_final_comparison import Jobs,ROOT,read,store
from supermimic_research.artifacts import file_pin


def run(out,bulk):
    # Only the launched learner needs CUDA. The coordinator copies the
    # canonical policy into an evaluable checkpoint on the host.
    jax.config.update("jax_platforms","cpu")
    source=ROOT/"runs/phase2_final_comparison_v1"
    parent=read(ROOT/"configs/phase2_final_comparison.json")
    reference,=(ROOT/"runs/wuji_sdk_default_v1/flash").rglob("data.parquet")
    export=read(reference.with_name("export.json"))
    if export.get("finger_retargeter")!="wuji_sdk":raise ValueError("Expected default SDK reference")
    with np.load(reference.with_name("reference_inputs.npz")) as a,np.load(ROOT/"runs/wuji_sdk_hocap_v1/angles/cocoa.npz") as b:
        np.testing.assert_array_equal(a["robot_joint_positions"],b["finger_q"])
    teacher=Path(parent["shared_actor"])
    if file_pin(teacher)["sha256"]!=parent["shared_actor_sha256"]:raise ValueError("Wrong shared checkpoint")
    canonical=Path(parent["canonical_initial"])
    steps=parent["budgets"]
    prior_jobs=read(source/"jobs.json")
    template,=[j["command"] for j in prior_jobs if j["job"]=="subject_9_cold_single_104640_train" and j["status"]=="completed"]
    stage=source/"subject_9/stages/contract.json"
    source_binding=read(source/"subject_9_shared_actor_0_eval_binding.json")
    for device in ("cpu","cuda"):
        cert=read(source/f"subject_9_force_{device}_a1/report.json")["rows"]
        assert len(cert)==2 and all(r["passed"] and r["box_table_geom_solref_ms"]==6 for r in cert)
    old_ref,=(source/"subject_9/input").rglob("data.parquet")
    for suffix in ("object.urdf","collision.obj"):
        old,=(source/"subject_9/input/assets").rglob(suffix)
        new,=(ROOT/"runs/wuji_sdk_default_v1/flash/assets").rglob(suffix)
        assert file_pin(old)["sha256"]==file_pin(new)["sha256"]
    with np.load(old_ref.with_name("reference_inputs.npz")) as a,np.load(reference.with_name("reference_inputs.npz")) as b:
        for k in ("robot_root_position","robot_root_wxyz","frames","object_body_position","object_body_wxyz"):
            np.testing.assert_array_equal(a[k],b[k])
    plan=dict(target="HO-Cap subject 9 G07_2",reference=file_pin(reference),sdk_export=file_pin(reference.with_name("export.json")),
        wrist="existing common palm registration; no supplementary blue-carton translation",
        teacher=file_pin(teacher),canonical=file_pin(canonical/"state_0.safetensors"),evaluation_stage=file_pin(stage),
        training_template=template,endpoint_steps=steps,seed=42,worlds=192,physics_ms=6,friction=.7,
        grasp="At least 6 consecutive source-air intervals, peak-relative height >=50% of source peak, hand normal load >=0.1 bodyweight and table load <0.05 bodyweight in each interval.",
        complete="Frozen full-source base + stage gates and independent repeats. No object assistance at inference.",
        accounting="Uninterrupted per-arm training; checkpoint publication elapsed from launch; separate observed verification wall and occupied GPU time. Endpoint testing after training. Include zero-update checks.")
    if (out/"plan.json").exists() and read(out/"plan.json")!=plan:raise ValueError("Plan differs from prior run")
    store(out/"plan.json",plan)
    jobs=Jobs(out)
    bulk.mkdir(exist_ok=True,parents=True)
    # Attach deployment metadata to the original zero-step actor weights for the existing evaluator.
    cold0=out/"cold_zero.safetensors"
    if not cold0.exists():
        meta=read_checkpoint_metadata(teacher)
        conf=instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig)
        _,blank=create_actor_template(conf,276,26)
        zero,_=load_actor_checkpoint(canonical/"policy_0.safetensors",blank)
        save_actor_checkpoint(cold0,zero,metadata={**meta,"environment_steps":"0","global_update_step":"0","curriculum_stage":"0"})
    def score(arm,at,actor):
        label=f"{arm}_{at}_eval"
        if not inspect_actor(actor)["usable"]:
            store(out/(label+"_nonfinite.json"),dict(arm=arm,steps=at,qualified=False,health=inspect_actor(actor)))
            return
        binding=out/(label+"_binding.json")
        store(binding,dict(source_binding,actor_sha256=file_pin(actor)["sha256"],parquet_sha256=plan["reference"]["sha256"],
            methods=["actor"],steps=at,stream=arm,scope="Seen-source SDK development reference comparison",freeze=file_pin(out/"plan.json")))
        folder=out/"{attempt}"
        jobs.run(label,[sys.executable,"-u","tools/run_phase2_online_development.py","--config",ROOT/parent["local_protocol"],
            "--protocol",ROOT/"configs/hocap_carton_evaluation.json","--parquet",reference,"--models",ROOT/parent["models"],
            "--checkpoint",actor,"--out",folder,"--formal-binding",binding],folder/"actor_result.json")
    for arm,ck in (("cold",cold0),("warm",teacher)):
        score(arm,0,ck)
    for arm in ("cold","warm"):
        cmd=list(template)
        cmd[cmd.index("--out")+1]=str(bulk/"{attempt}")
        cmd[cmd.index("--steps")+1]=str(steps[-1])
        cmd[cmd.index("--parquet")+1]=str(reference)
        cmd[cmd.index("--evaluation-adaptation")]="--development-adaptation"
        if arm=="warm":
            cmd.extend(["--adapt-from-actor",str(teacher)])
        result=jobs.run(arm+"_train",cmd,bulk/"{attempt}/result.json",gpu=True)
        assert read(result)["learner_steps"]==steps[-1]
        ckdir=result.parent/"checkpoints"
        for at in steps[1:]:
            score(arm,at,ckdir/f"policy_{at}.safetensors")
    store(out/"completed.json",dict(plan=file_pin(out/"plan.json"),jobs=file_pin(jobs.ledger)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--bulk",required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.out.resolve(),a.bulk.resolve())
