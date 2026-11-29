"""Continue both SDK lineages from paired state/replay until measured plateau or a numerical failure."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from heldout_teacher_health import inspect_actor
from run_phase2_final_comparison import ROOT,Jobs,read,store
from supermimic_research.artifacts import file_pin,verify_file_pin


def trends(series,begin,rules):
    width=rules["mean_window"]
    blocks=[]
    for i in range(6):
        subset=[r for r in series if begin+i*width<r["step"]<=begin+(i+1)*width]
        if len(subset)<width//1536-2:
            raise ValueError("Incomplete loss window")
        block={}
        for k in rules["loss_absolute_range"]:
            vals=np.asarray([r["metrics"][f"sac/{k}_loss_mean_per_update"] for r in subset],dtype=float)
            if not np.isfinite(vals).all():
                raise FloatingPointError(f"Nonfinite {k} loss")
            block[k]=float(vals.mean())
        blocks.append(block)
    periods=[]
    for group in (blocks[:3],blocks[3:]):
        tests={}
        for k,atol in rules["loss_absolute_range"].items():
            vals=np.array([v[k] for v in group])
            limit=max(atol,rules["loss_relative_range"]*np.abs(vals).mean())
            tests[k]=dict(range=float(np.ptp(vals)),limit=float(limit),flat=bool(np.ptp(vals)<=limit))
        periods.append(tests)
    return dict(blocks=blocks,periods=periods,flat=all(t["flat"] for period in periods for t in period.values()))


def eval_row(result,air,h0,hmax):
    s=read(result)
    with np.load(result.with_name("actor.npz")) as z:
        pose=z["body_q"]
        oi,=np.flatnonzero(np.linalg.norm(pose[0,:,:3]-h0,axis=1)<2e-6)
        c=z["substep_contacts"].reshape(-1,40,6)
        loads=c[:,:,:2].mean(1)/(.15*9.81)
        supported=air[:len(c)]&(loads[:,0]>=.1)&(loads[:,1]<.05)
        lift=(pose[1:,oi,2]-h0[2])*1000
        edges=np.diff(np.r_[False,supported&(lift>=hmax*.5),False].astype(int))
        longest=int(max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0))
    if s["repeat_state_max_error"]!=0 or s["formal"]["repeats"][0]["source_intervals"]!=s["executed"]:
        raise ValueError("Independent dynamics replay did not reproduce")
    return dict(executed=s["executed"],requested=s["source_intervals"],supported=int(supported.sum()),air=int(air.sum()),
                grasp=longest>=6,streak=longest,release=s["formal"]["original"]["heldout_gates"]["release"],
                qualified=s["formal"]["qualified"],peak_lift_mm=s["metrics"]["peak_observed_lift_mm"],
                metrics=s["metrics"],failed_gates=[k for k,v in s["formal"]["original"]["heldout_gates"].items() if not v],
                score=file_pin(result))


def run(args):
    out=args.out.resolve(); bulk=args.bulk.resolve()
    prior=ROOT/"runs/s9_sdk_training_pair_v1"
    rules=read(args.config); p=read(prior/"plan.json")
    original=read(verify_file_pin(read(prior/"completed.json")["jobs"]))
    parents={a:next(j for j in original if j["job"]==a+"_train" and j["status"]=="completed") for a in ("cold","warm")}
    ref=verify_file_pin(p["reference"]); stage=verify_file_pin(p["evaluation_stage"])
    with np.load(stage.with_name("source_intervals.npz")) as f:
        air=f["airborne_intervals"]; source=f["source_poses"][:,:3,3]; h0=source[0]; hmax=1000*(source[:,2].max()-h0[2])
    bulk.mkdir(parents=True,exist_ok=True)
    manifest=dict(rules=file_pin(args.config),source=file_pin(prior/"completed.json"),curriculum_horizon=p["endpoint_steps"][-1],
                  source_plan=file_pin(prior/"plan.json"),original_train_receipts={a:j["receipt"] for a,j in parents.items()})
    if (out/"manifest.json").exists() and read(out/"manifest.json")!=manifest:raise ValueError("Changed continuation inputs")
    store(out/"manifest.json",manifest)
    jobs=Jobs(out)
    status={}
    # Rebuild state from verified successful job receipts on restart.
    for arm in parents:
        initial_result=verify_file_pin(parents[arm]["receipt"])
        status[arm]=dict(step=rules["start"],checkpoint_dir=str(initial_result.parent/"checkpoints"),state="running",reviews=[])
    while any(s["state"]=="running" for s in status.values()):
        for arm,s in status.items():
            if s["state"]!="running":continue
            begin=s["step"];end=begin+rules["chunk"]
            previous=Path(s["checkpoint_dir"])
            state=previous/f"state_{begin}.safetensors"; replay=previous/f"replay_{begin}.safetensors"
            volumes=[bulk,out]+[p for p in (Path("/mnt/c"),Path("/mnt/d")) if p.is_mount()]
            if min(shutil.disk_usage(v).free for v in volumes)<3*1024**3:
                raise OSError("Insufficient working space to complete next training tranche")
            cmd=list(parents[arm]["command"])
            for flag in ("--shared-initial-state","--adapt-from-actor"):
                if flag in cmd:
                    i=cmd.index(flag);del cmd[i:i+2]
            cmd[cmd.index("--steps")+1]=str(end)
            cmd[cmd.index("--checkpoint-every")+1]=str(rules["checkpoint_interval"])
            folder=bulk/"{attempt}"
            cmd[cmd.index("--out")+1]=str(folder)
            cmd+=["--resume-state",str(state),"--resume-replay",str(replay)]
            resume_pin=out/f"{arm}_{begin}_resume.json"
            rr=dict(state=file_pin(state),replay=file_pin(replay),paired=file_pin(previous/f"paired_{begin}.json"))
            if resume_pin.is_file() and read(resume_pin)!=rr:raise ValueError("Changed restore input")
            store(resume_pin,rr)
            try:
                result=jobs.run(f"{arm}_{end}_train",cmd,folder/"result.json",gpu=True)
            except RuntimeError:
                # Leave an operational failure resumable; never count it as a plateau.
                store(out/"interruption.json",dict(arm=arm,begin=begin,end=end,jobs=file_pin(jobs.ledger)))
                raise
            train=read(result); first=read(result.parent/"initial_learner.json")
            if train["learner_steps"]!=end or first["native_steps"]!=begin or train["per_reference_collected_steps_this_process"]!=end-begin:
                raise ValueError("Resume counters mismatch")
            series=[json.loads(line) for line in (result.parent/"learner_metrics.jsonl").read_text().splitlines()]
            store(out/f"{arm}_{end}_loss.json",[dict(step=r["step"],**{k:r["metrics"][f"sac/{k}_loss_mean_per_update"]
                  for k in rules["loss_absolute_range"]}) for r in series])
            try:loss=trends(series,begin,rules)
            except FloatingPointError as error:loss=dict(flat=False,error=str(error))
            scores=[]
            checkpoints=result.parent/"checkpoints"
            for at in range(begin+rules["checkpoint_interval"],end+1,rules["checkpoint_interval"]):
                ck=checkpoints/f"policy_{at}.safetensors"
                health=inspect_actor(ck)
                if not health["usable"]:
                    scores.append(dict(step=at,unusable=True,health=health));continue
                binding=read(prior/f"{arm}_418560_eval_binding.json")
                binding.update(actor_sha256=file_pin(ck)["sha256"],steps=at)
                bp=out/f"{arm}_{at}_binding.json";store(bp,binding)
                dest=out/"{attempt}"
                receipt=jobs.run(f"{arm}_{at}_eval",[sys.executable,"-u","tools/run_phase2_online_development.py",
                    "--config","configs/phase2_online_development.json","--protocol","configs/hocap_carton_evaluation.json",
                    "--parquet",ref,"--models","runs/phase2_contact6_online_models_v1","--checkpoint",ck,"--out",dest,
                    "--formal-binding",bp],dest/"actor_result.json")
                scores.append(dict(step=at,**eval_row(receipt,air,h0,hmax)))
            usable=all(not x.get("unusable") for x in scores)
            physical=bool(usable and all(len({x[k] for x in scores})==1 for k in ("grasp","release","qualified"))
                and np.ptp([x["executed"]/x["requested"] for x in scores])<=rules["physical_coverage_range"]
                and np.ptp([x["supported"]/x["air"] for x in scores])<=rules["air_support_range"])
            review=dict(begin=begin,end=end,loss=loss,physical_plateau=physical,scores=scores,
                        optimizer_updates=train["optimizer_updates"],wall_train_s=train["wall_seconds"])
            s["reviews"].append(review)
            s.update(step=end,checkpoint_dir=str(checkpoints))
            if not usable or "error" in loss:s["state"]="numerical_failure"
            elif loss["flat"] and physical:s["state"]="plateau"
            store(out/"progress.json",status)
    store(out/"finished.json",dict(states={a:s["state"] for a,s in status.items()},progress=file_pin(out/"progress.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--bulk",required=True,type=Path)
    p.add_argument("--config",type=Path,default=ROOT/"configs/s9_sdk_convergence.json")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
