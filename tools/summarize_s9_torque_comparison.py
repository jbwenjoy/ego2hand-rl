"""Summarize matched S9 torque-observation endpoints and publication-time costs."""
from datetime import datetime
import json
from pathlib import Path
import numpy as np

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def read(path):
    return json.loads(path.read_bytes())


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/"runs/s9_torque_observation_v1"
    plan_file=root/"configs/s9_torque_observation.json"
    plan=read(plan_file)
    jobs=read(out/"jobs.json")
    completed={r["job"]:r for r in jobs if r["status"]=="completed"}
    progress=read(out/"progress.json")
    arms={}
    for arm,dimension in plan["arms"].items():
        scores=progress["scores"][arm]
        summary=[]
        eval_wall=0.
        prior_train=0.
        for r in scores:
            step=r["step"]
            end=plan["period"] if step<=plan["period"] else plan["end"]
            job=completed[f"{arm}_{end}_train"]
            result=Path(job["receipt"]["path"])
            training=result.parent
            schema=read(training/"policy_schema.json")["observation"]
            if schema["dimension"]!=dimension:
                raise ValueError("Unexpected policy observation layout")
            checkpoint=training/"checkpoints"/f"policy_{step}.safetensors" if step else training/"policy_0.safetensors"
            ej=completed[f"{arm}_{step}_eval"]
            score_path=Path(ej["receipt"]["path"])
            score=read(score_path)
            evaluated_actor=read(score_path.with_name("inputs.json"))["actor"]
            assert file_pin(checkpoint)["sha256"]==evaluated_actor["sha256"]
            assert score["repeat_state_max_error"]==0
            if step==2*plan["period"]:
                prior_train=completed[f"{arm}_{plan['period']}_train"]["wall_s"]
            started=datetime.fromisoformat(job["started_at"]).timestamp()
            ended=datetime.fromisoformat(job["ended_at"]).timestamp()
            training_elapsed=checkpoint.stat().st_mtime-started
            if not 0<=training_elapsed<=ended-started:
                raise ValueError("Actor publication timestamp outside its training run")
            train_seconds=prior_train+(job["wall_s"] if step==end else training_elapsed)
            eval_wall+=ej["wall_s"]
            summary.append(dict(step=step,training_seconds=train_seconds,
                training_and_scheduled_scoring_seconds=train_seconds+eval_wall,executed=r["executed"],
                supported=r["supported"],grasp=r["grasp"],release=r["release"],qualified=r["qualified"],
                air_loaded_slip_rms_mm_s=r["metrics"]["source_air_loaded_slip_rms_mm_s"],
                prefix_loaded_slip_rms_mm_s=r["metrics"]["prefix_loaded_slip_rms_mm_s"],score=file_pin(score_path)))
        arm_jobs=[j for j in jobs if j["job"].startswith(arm+"_") and
                  (arm!="contact" or not j["job"].startswith("contact_torque_"))]
        arm_train=[r for r in arm_jobs if r["job"].endswith("_train") and r["status"]=="completed"]
        rates=[]
        for j in arm_train:
            log=Path(j["receipt"]["path"]).with_name("learner_metrics.jsonl")
            rates.extend(reading["metrics"]["throughput/env_steps_per_second"] for line in log.read_bytes().splitlines()
                         if (reading:=json.loads(line))["metrics"].get("throughput/env_steps_per_second") is not None)
        trend=out/(arm+"_loss_trend.json")
        arms[arm]=dict(rows=summary,first_grasp=next((r for r in summary if r["grasp"]),None),
                       first_strict=next((r for r in summary if r["qualified"]),None),
                       training_process_seconds=sum(r["wall_s"] for r in arm_train),
                       median_logged_native_steps_per_s=float(np.median(rates)) if rates else None,
                       failed_attempt_seconds=sum(r["wall_s"] for r in arm_jobs if r["status"]=="failed"),
                       loss_plateau=read(trend)["flat"] if trend.exists() else None)
    write_json(out/"comparison.json",dict(protocol=file_pin(plan_file),arms=arms,
               completed=all([r["step"] for r in arm["rows"]]==list(range(0,plan["end"]+1,plan["period"]))
                             for arm in arms.values()),scope="One seen cocoa-can demonstration, one seed. Milestones are observed checkpoints."))


if __name__=="__main__":
    main()
