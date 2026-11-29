"""Serial single-card adaptation and independent no-assistance CPU scoring of frozen targets."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from heldout_teacher_health import inspect_actor
from supermimic_research.artifacts import file_pin


ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def store(path,record):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


class Jobs:
    def __init__(self,out):
        self.out=out
        self.ledger=out/"jobs.json"
        self.rows=read(self.ledger) if self.ledger.exists() else []

    def run(self,label,command,receipt,*,gpu=False):
        done=[r for r in self.rows if r["job"]==label and r["status"]=="completed"]
        if done:
            pin=done[-1]["receipt"]
            if file_pin(pin["path"])["sha256"]!=pin["sha256"]:
                raise ValueError("Changed completed job receipt")
            return Path(pin["path"])
        attempt=1+sum(r["job"]==label for r in self.rows)
        token=f"{label}_a{attempt}"
        cmd=[str(x).replace("{attempt}",token) for x in command]
        path=Path(str(receipt).replace("{attempt}",token))
        row=dict(job=label,attempt=attempt,status="running",gpu=gpu,command=cmd,
                 started_at=datetime.now(timezone.utc).isoformat())
        self.rows.append(row)
        store(self.ledger,self.rows)
        env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONPATH":str(ROOT/"src")}
        if not gpu:
            env.update(CUDA_VISIBLE_DEVICES="-1",JAX_PLATFORMS="cpu")
        start=perf_counter()
        with (self.out/(token+".log")).open("x") as log:
            proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        row.update(wall_s=perf_counter()-start,exit_code=proc.returncode,ended_at=datetime.now(timezone.utc).isoformat())
        ready=proc.returncode==0 and path.is_file()
        row["status"]="completed" if ready else "failed"
        if ready:
            row["receipt"]=file_pin(path)
        store(self.ledger,self.rows)
        if not ready:
            raise RuntimeError(f"{label} failed; inspect {token}.log")
        return path


def execute(args):
    out=args.out.resolve()
    p=read(args.config)
    freeze=read(out/"freeze.json")
    if freeze["protocol"]["sha256"]!=file_pin(args.config)["sha256"]:
        raise ValueError("Protocol changed after target release")
    for pin in [freeze["local"],freeze["stages"],freeze["quality"],*freeze["models"]]:
        ref=ROOT/str(pin["path"]).replace("\\","/").split("/supermimic-research/")[-1]
        if file_pin(ref)["sha256"]!=pin["sha256"]:
            raise ValueError(f"Changed frozen input {ref}")
    actor=Path(p["shared_actor"])
    if file_pin(actor)["sha256"]!=p["shared_actor_sha256"]:
        raise ValueError("Changed teacher")
    jobs=Jobs(out)
    bulk=args.bulk.resolve()
    bulk.mkdir(parents=True,exist_ok=True)
    force={}
    targets={}
    for subject in p["subjects"]:
        target=out/subject
        parquet,=(target/"input").rglob("data.parquet")
        export=read(parquet.with_name("export.json"))
        stage=target/"stages/contract.json"
        if (export["frozen_recipe"]["sha256"]!=file_pin(out/"freeze.json")["sha256"] or
                read(stage)["recipe_freeze_sha256"]!=export["frozen_recipe"]["sha256"] or
                not read(stage)["scorable"] or export["sequence"]!=p["expected_sequence"][subject]):
            raise ValueError("Target differs from frozen release")
        targets[subject]=(parquet,stage)
    cache=args.upstream.parent/"cache/warp"
    for subject,(parquet,stage) in targets.items():
        checks=[]
        for device in ["cpu","cuda:0"]:
            folder=out/"{attempt}"
            result=jobs.run(subject+"_force_"+device.split(":")[0],[sys.executable,"-u","tools/validate_flash_wuji_contact_force.py",
                "--checkpoint",actor,"--parquet",parquet,"--device",device,"--corrected-only","--contact-ms","6",
                "--warp-cache",cache,"--out",folder],folder/"report.json",gpu=device!="cpu")
            rows=read(result)["rows"]
            checks.append(len(rows)==2 and all(r["passed"] and r["box_table_geom_solref_ms"]==6 for r in rows))
        force[subject]=all(checks)

    def evaluate(subject,stream,steps,ckpt):
        parquet,stage=targets[subject]
        methods=["actor"] if stream=="cold_single" else ["actor","world_model"]
        label=f"{subject}_{stream}_{steps}_eval"
        health=inspect_actor(ckpt)
        if not health["usable"]:
            store(out/(label+"_nonfinite.json"),dict(stream=stream,subject=subject,steps=steps,
                qualified=False,methods=methods,checkpoint=file_pin(ckpt),health=health))
            return
        binding=out/(label+"_binding.json")
        record=dict(actor_sha256=file_pin(ckpt)["sha256"],sequence=p["expected_sequence"][subject],methods=methods,
            parquet_sha256=file_pin(parquet)["sha256"],stage_path=str(stage),stage_sha256=file_pin(stage)["sha256"],
            force_validated=force[subject],steps=steps,stream=stream,freeze=file_pin(out/"freeze.json"))
        if binding.exists() and read(binding)!=record:
            raise ValueError(f"Binding changed: {binding}")
        store(binding,record)
        folder=out/"{attempt}"
        jobs.run(label,[sys.executable,"-u","tools/run_phase2_online_development.py","--config",ROOT/p["local_protocol"],
            "--protocol",ROOT/"configs/hocap_carton_evaluation.json","--parquet",parquet,"--models",ROOT/p["models"],
            "--checkpoint",ckpt,"--out",folder,"--formal-binding",binding],folder/(methods[-1]+"_result.json"))

    for subject in p["subjects"]:
        evaluate(subject,"shared_actor",0,actor)
    previous={}
    failures=[]
    for j,steps in enumerate(p["budgets"][1:]):
        for i,subject in enumerate(p["subjects"]):
            streams=["cold_single","shared_actor"]
            if (i+j)%2:
                streams.reverse()
            for stream in streams:
                key=subject,stream
                if key in failures:
                    continue
                label=f"{subject}_{stream}_{steps}_train"
                folder=bulk/"{attempt}"
                parquet,_=targets[subject]
                cmd=[sys.executable,"-u","tools/run_wuji_multiref_flashsac.py","train","--upstream",args.upstream,
                     "--assets",ROOT/"runs/flashchord_wuji_asset_v1","--out",folder,"--worlds-per-reference",p["worlds"],
                     "--device","cuda:0","--steps",steps,"--log-interval",8,"--checkpoint-every",p["budgets"][1],
                     "--parquet",parquet,"--evaluation-adaptation","--curriculum-horizon-steps",p["budgets"][-1]]
                override=["training.replay.capacity=131072","training.replay.minimum_size=3072","training.replay.batch_size=128",
                    "training.updates_per_collection=6","training.optimization.learning_rate_schedule_updates=100000",
                    f"reset.seed={p['reset_seed']}",f"training.seed={p['actor_seed']}"]
                for option in read(ROOT/"configs/flashchord_wuji_physics_v2.json")["overrides"]:
                    override.append(option.replace("flash_solver.WujiSimConfig","phase2_contact.CartonContact6Config"))
                for option in override:
                    cmd+=["--override",option]
                if key in previous:
                    prior,at=previous[key]
                    cmd+=["--resume-state",prior/f"state_{at}.safetensors","--resume-replay",prior/f"replay_{at}.safetensors"]
                else:
                    cmd+=["--shared-initial-state",p["canonical_initial"]]
                    if stream=="shared_actor":
                        cmd+=["--adapt-from-actor",actor]
                try:
                    result=jobs.run(label,cmd,folder/"result.json",gpu=True)
                except RuntimeError:
                    failures.append(key)
                    continue
                allocation=read(result.parent/"allocated.json")[0]
                if allocation["solver_conditioning"].get("box_table_geom_solref_ms")!=6 or read(result)["declared_target_steps"]!=steps:
                    raise ValueError("Training physical settings or endpoint mismatch")
                ckdir=result.parent/"checkpoints"
                previous[key]=ckdir,steps
                evaluate(subject,stream,steps,ckdir/f"policy_{steps}.safetensors")
    store(out/"batch_status.json",dict(completed=not failures,unresolved_training_streams=failures,ledger=file_pin(jobs.ledger)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("out","bulk","upstream","config"):
        parser.add_argument("--"+k,type=Path,required=True)
    a=parser.parse_args()
    with (a.out/".batch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(a)
