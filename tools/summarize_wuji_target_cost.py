"""Read the transfer job receipts; report costs to checked qualification endpoints."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from supermimic_research.strict_json import write_json


def read(path):
    return json.loads(path.read_bytes())


def summarize(folder):
    plan=read(folder/"protocol.json")
    ledger=read(folder/"jobs.json") if (folder/"jobs.json").exists() else []
    arms=plan["commands"]
    root=Path(__file__).resolve().parents[1]
    shared=read(root/"runs/multiskill_three_development_v1/jobs.json")
    pilot=read(root/"runs/multiskill_relation_training_v1/jobs.json")
    endpoints=plan.get("target_steps",plan.get("score_steps"))
    paired=(folder/"equal_source_pair_amendment.json").is_file()
    result={}
    for arm,cmd in arms.items():
        prefix=arm+"_paired" if paired and arm in ("cross_209280","within_209280") else arm
        method=[r for r in ledger if r["job"]==prefix+"_train"]
        evals=[r for r in ledger if r["job"] in {f"{prefix}_{n}" for n in endpoints}]
        extra=[r for r in ledger if prefix!=arm and r["job"]==arm+"_train"]
        ck=Path(cmd[cmd.index("--adapt-from-actor")+1])
        pretrain=0.
        if arm!="cold":
            source_jobs=shared if arm.startswith("within") else pilot
            src=next(r for r in source_jobs if str(ck).startswith(r["command"][r["command"].index("--out")+1]+"/") and r["gpu"])
            # Charge all failed attempts for this method before its source actor became available.
            start=datetime.fromisoformat(src["started_at"]).timestamp()
            pretrain=sum(r["wall_s"] for r in source_jobs if r["job"]==src["job"] and r["attempt"]<src["attempt"])
            pretrain+=max(0.,min(src["wall_s"],ck.stat().st_mtime-start))
        scores=[]
        first=None
        for n in endpoints:
            completed=[r for r in evals if r["job"]==f"{prefix}_{n}" and r["status"]=="completed"]
            if not completed:continue
            job=completed[-1]
            path=Path(job["receipt"]["path"]).with_name("qualification.json")
            if not path.exists():continue
            q=read(path)
            scores.append(dict(target_steps=n,qualified=q["qualified"],path=str(path)))
            if first is None and q["qualified"]:
                # This protocol evaluates after fitting. Use the actual acceptance time.
                t=datetime.fromisoformat(job["ended_at"])-datetime.fromisoformat(method[0]["started_at"])
                first=dict(target_steps=n,target_elapsed_seconds=t.total_seconds(),including_source_seconds=t.total_seconds()+pretrain)
        result[arm]=dict(source_training_to_actor_seconds=pretrain,target_training_seconds=sum(r.get("wall_s",0) for r in method),
                         excluded_unmatched_target_training_seconds=sum(r.get("wall_s",0) for r in extra),
                         target_evaluation_seconds=sum(r.get("wall_s",0) for r in evals),scored=scores,
                         first_checked_qualification=first,complete=len(scores)==len(endpoints))
    write_json(folder/"qualification_cost.json",dict(arms=result,scope="Observed job wall times at this acquisition. Source cost up to the saved actor file includes prior failed runs on its production path. Excluded unmatched training is charged separately and never scored. Data preparation and unrelated research probes are outside this subtotal. A null first success is censored at the last scored budget."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    summarize(parser.parse_args().folder)
