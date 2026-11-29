"""Paired CPU closed-loop contact sensitivity of the frozen 920832-step S9 actor."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import warp as wp

from evaluate_flash_wuji_quality import score,source_truth
from evaluate_wuji_heldout import one
from flash_chord.configuration import instantiate_typed
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.environment import WarpRLEnv
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference
from probe_flash_wuji_replay import rebuilt
from run_phase2_online_development import step
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.ego.source_stage_contract import load_frozen_stages
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.runtime.flash_quality import SolverRecorder, STATES,repeat_control_trajectory
from supermimic_research.runtime.phase2_contact import (
    Hand12Carton6Config, configure_carton_contacts, configure_hand_contacts,
)
from supermimic_research.strict_json import write_json


def read(p):
    return json.loads(p.read_bytes())


PRESETS={"baseline":(20.,1.5),"medium":(12.,1.5),"hard":(6.,1.5),"hard_d1":(6.,1.)}


class MixedRecorder(SolverRecorder):
    def __init__(self,env):
        super().__init__(env)
        self.effective={}
        self.table_pen=0.
        self.hand_table_ms=0.

    def step(self,s0,s1,control,contacts,dt):
        super().step(s0,s1,control,contacts,dt)
        n=int(contacts.rigid_contact_count.numpy()[0])
        a,b=contacts.rigid_contact_shape0.numpy()[:n],contacts.rigid_contact_shape1.numpy()[:n]
        d=self.solver.mjw_data.contact
        # update_contacts preserves native contact order; verify identity for every contact.
        native=self.solver.mjc_geom_to_newton_shape.numpy()[0][d.geom.numpy()[:n]]
        np.testing.assert_array_equal(np.sort(native,axis=1),np.sort(np.column_stack((a,b)),axis=1))
        sr=d.solref.numpy()[:n]
        dist=d.dist.numpy()[:n]
        hand0,hand1=np.isin(a,self.hand_ids),np.isin(b,self.hand_ids)
        obj0,obj1=np.isin(a,self.object_ids),np.isin(b,self.object_ids)
        tab0,tab1=np.isin(a,self.support_ids),np.isin(b,self.support_ids)
        masks=dict(hand_box=(hand0&obj1)|(hand1&obj0),hand_self=hand0&hand1,
                   hand_table=(hand0&tab1)|(hand1&tab0),box_table=(obj0&tab1)|(obj1&tab0))
        for name,mask in masks.items():
            if mask.any():
                self.effective.setdefault(name,set()).update(map(tuple,sr[mask].tolist()))
        if masks["hand_table"].any():
            pen=-float(dist[masks["hand_table"]].min())*1000
            self.table_pen=max(self.table_pen,pen)
            self.hand_table_ms+=float(pen>0)*dt*1000


def main(out,preset,device="cpu",checkpoint=None):
    wp.set_device(device)
    parent=Path("runs/s9_sdk_convergence_v1/cold_920832_eval_a1")
    inp=read(parent/"inputs.json")
    actor_path,parquet=[verify_file_pin(inp[k]) for k in ("actor","reference")]
    if checkpoint is not None:
        actor_path = checkpoint
    meta=read_checkpoint_metadata(actor_path)
    tc=instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig)
    stage=replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.)
    ms,ratio=PRESETS[preset]
    truth,human,frames=source_truth(parquet)
    stages=Path("runs/phase2_final_comparison_v1/subject_9/stages/contract.json")
    masks,contract=load_frozen_stages(stages,contract_sha256=file_pin(stages)["sha256"],
        raw_source_report_sha256=read(parquet.with_name("export.json"))["raw_source"]["sha256"],frames=frames,truth=truth)
    def factory():
        if preset == "medium":
            profile = f"{Hand12Carton6Config.__module__}.{Hand12Carton6Config.__name__}"
            e = rebuilt(parquet, actor_path, True, sim_profile=profile)
        else:
            e=rebuilt(parquet,actor_path,True)
            configure_carton_contacts(e,6)
            configure_hand_contacts(e,ms,ratio)
        WarpRLEnv(e).set_curriculum(stage)
        e.reset(frame_id=0)
        assert not e.config.auto_reset and not e.config.voc.max_force and not e.config.voc.max_torque
        return e
    out.mkdir(parents=True,exist_ok=False)
    env=factory();rec=MixedRecorder(env);extent=scan_extents_m(parquet)
    actor,act,key,_=load_policy_for_inference(str(actor_path),tc,jnp.zeros((1,env.observation_dim+len(extent))),26,deterministic=True,device=jax.devices("cpu")[0])
    with np.load(parent/"actor.npz") as f:
        for k in STATES:np.testing.assert_allclose(getattr(env.state_0,k).numpy(),f[k][0],rtol=0,atol=0 if device=="cpu" else 1e-6)
    stopped=dict(failed=False,truncated=False,reason="source final sample",termination_causes=[])
    for i in range(len(frames)-1):
        obs=jnp.asarray(np.r_[env.observation.numpy().ravel(),extent][None])
        action,key=act(actor,obs,key)
        ended=step(env,np.asarray(action).ravel(),i)
        rec.end_frame()
        if ended:
            stopped=dict(failed=bool(env.done.numpy()[0]) or i<len(frames)-2,truncated=bool(env.truncation.numpy()[0]),
                reason="native episode ended",termination_causes=[n for n,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]])
            break
    rec.close();trace=rec.materialize()
    if preset=="baseline" and device=="cpu" and checkpoint is None:
        with np.load(parent/"actor.npz") as f:
            for k in (*STATES,"substep_contacts"):np.testing.assert_array_equal(trace[k],f[k])
    _,_,again,repeat_stop=repeat_control_trajectory(factory,trace,stopped,len(frames))
    differences={}
    same_lengths=True
    for k in (*STATES,"substep_contacts"):
        common=min(len(trace[k]),len(again[k]))
        differences[k]=float(np.max(np.abs(trace[k][:common]-again[k][:common])))
        same_lengths &= len(trace[k]) == len(again[k])
    if device=="cpu":
        for k in differences:np.testing.assert_array_equal(trace[k],again[k])
    state_error = max(differences[k] for k in STATES)
    m,_,g=score(trace,truth,human,frames,env,rec,read(Path("configs/hocap_carton_evaluation.json")),"subject9_G07_2",stopped,state_error)
    g["recorded_command_replay"] &= same_lengths
    physical=one(trace,g,stopped,masks,contract,{},rec.obj_id,float(env.model.body_mass.numpy()[rec.obj_id]),40)
    loads=trace["substep_contacts"][:,:2]
    write_json(out/"report.json",dict(script=file_pin(__file__),policy=file_pin(actor_path),reference=file_pin(parquet),
        preset=preset,hand_solref=[ms/1000,ratio],effective={k:[list(v) for v in sorted(s)] for k,s in rec.effective.items()},
        executed=i+1,stop=stopped,metrics=m,physical=physical,hand_table_pen_mm=rec.table_pen,
        hand_table_pen_ms=rec.hand_table_ms,peak_hand_box_normal_load_N=float(loads[:,0].max()),
        device=device,repeat_exact=same_lengths and all(v==0 for v in differences.values()),
        repeat_executed=len(again["body_q"])-1,repeat_stop=repeat_stop,repeat_max_abs=differences))
    print(preset,i+1,m["max_carton_penetration_mm"],m["max_self_penetration_mm"],m["peak_observed_lift_mm"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("preset",choices=PRESETS)
    p.add_argument("--device",choices=["cpu","cuda:0"],default="cpu")
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();main(a.out,a.preset,a.device,a.checkpoint)
