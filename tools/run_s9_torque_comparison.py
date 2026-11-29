"""Train, score and account for contact-only, torque-only and combined Wuji actors."""
import json
from pathlib import Path
import sys
import numpy as np

from continue_s9_sdk_training import eval_row, trends
from run_phase2_final_comparison import Jobs, ROOT, read, store
from supermimic_research.artifacts import file_pin,verify_file_pin


def main():
    out=ROOT/"runs/s9_torque_observation_v1"
    protocol=ROOT/"configs/s9_torque_observation.json"
    plan=read(protocol)
    original=read(ROOT/plan["reference"])
    ref=verify_file_pin(original["reference"])
    stage=verify_file_pin(original["evaluation_stage"])
    template=original["training_template"]
    upstream=Path(template[template.index("--upstream")+1])
    bulk=upstream.parent/"experiments/s9_torque_observation_v1"
    bulk.mkdir(parents=True,exist_ok=True)
    jobs=Jobs(out)
    for device in ("cpu","cuda"):
        test=read(out/f"test_{device}.json")
        assert [r["width"] for r in test["rows"]]==[276,296,170]
        assert all(r["mixed_auto_reset"] and r["maximum_absolute_error"]<2e-6 for r in test["rows"][1:])
    scoring=out/"scoring.json"
    store(scoring,dict(methods=["actor"],contact_ms=6,sim_profile=plan["hand_physics"],horizon=3,measure_contact_slip=True))
    fixture=Path(read(ROOT/"runs/s9_hand_stiffness_rollouts_v2/baseline/report.json")["policy"]["path"])
    force=True
    for device in ("cpu","cuda:0"):
        folder=out/"{attempt}"
        report=jobs.run("force_"+device.split(":")[0],[sys.executable,"-u","tools/validate_flash_wuji_contact_force.py",
            "--parquet",ref,"--checkpoint",fixture,"--sim-profile",plan["hand_physics"],"--contact-ms","6",
            "--corrected-only","--device",device,"--warp-cache",upstream.parent/"cache/warp","--out",folder],folder/"report.json",gpu=device!="cpu")
        force &= all(r["passed"] for r in read(report)["rows"])
    with np.load(stage.with_name("source_intervals.npz")) as masks:
        air=masks["airborne_intervals"]; source=masks["source_poses"][:,:3,3]; h0=source[0]
        hmax=float(1000*(source[:,2].max()-h0[2]))
    period=plan["period"]
    scores={arm:[] for arm in plan["arms"]}
    costs={arm:dict(training_s=0.,scoring_s=0.) for arm in scores}
    previous={}
    for end in (period,plan["end"]):
        for arm,width in plan["arms"].items():
            folder=bulk/"{attempt}"
            cmd=template.copy()
            cmd[cmd.index("--evaluation-adaptation")]="--development-adaptation"
            del cmd[cmd.index("--shared-initial-state"):cmd.index("--shared-initial-state")+2]
            for key,value in (("--parquet",ref),("--out",folder),("--steps",end),("--checkpoint-every",period),
                              ("--curriculum-horizon-steps",plan["curriculum_horizon"])):
                cmd[cmd.index(key)+1]=str(value)
            cmd[next(i for i,v in enumerate(cmd) if v.startswith("sim._target_="))]="sim._target_="+plan["hand_physics"]
            if arm!="contact":
                cmd+=["--override","observation._target_=supermimic_research.runtime.flash_torque.TorqueObservationConfig"]
            if arm=="torque":
                cmd+=["--override","observation.contact_position.enabled=false","--override","observation.contact_direction.enabled=false"]
            if arm not in previous:
                cmd+=["--save-initial-policy"]
                first=0
            else:
                ckdir=previous[arm]/"checkpoints"
                cmd+=["--resume-state",str(ckdir/f"state_{period}.safetensors"),"--resume-replay",str(ckdir/f"replay_{period}.safetensors")]
                first=period*2
            label=f"{arm}_{end}_train"
            result=jobs.run(label,cmd,folder/"result.json",gpu=True)
            assert read(result)["learner_steps"]==end
            train_dir=result.parent
            schema=read(train_dir/"policy_schema.json")["observation"]
            names=[b["name"] for b in schema["blocks"]]
            assert schema["dimension"]==width and (any("actuator_torque" in n for n in names)==(arm!="contact"))
            assert (any(n.startswith("contact_right_") for n in names)==(arm!="torque"))
            costs[arm]["training_s"]+=read(train_dir/"process_wall.json")["wall_seconds"]
            previous[arm]=train_dir
            for at in range(first,end+1,period):
                actor=train_dir/"policy_0.safetensors" if at==0 else train_dir/"checkpoints"/f"policy_{at}.safetensors"
                name=f"{arm}_{at}_eval"
                binding=out/(name+"_binding.json")
                store(binding,dict(actor_sha256=file_pin(actor)["sha256"],parquet_sha256=file_pin(ref)["sha256"],
                    methods=["actor"],sequence="subject9_G07_2",stage_path=str(stage),stage_sha256=file_pin(stage)["sha256"],
                    force_validated=force,steps=at,stream=arm,freeze=file_pin(protocol)))
                dest=out/"{attempt}"
                receipt=jobs.run(name,[sys.executable,"-u","tools/run_phase2_online_development.py","--config",scoring,
                    "--protocol",ROOT/"configs/hocap_carton_evaluation.json","--models",out,"--parquet",ref,
                    "--checkpoint",actor,"--formal-binding",binding,"--out",dest],dest/"actor_result.json")
                scores[arm].append(dict(step=at,**eval_row(receipt,air,h0,hmax)))
                costs[arm]["scoring_s"]+=next(j["wall_s"] for j in reversed(jobs.rows) if j["job"]==name and j["status"]=="completed")
                store(out/"progress.json",dict(scores=scores,costs=costs))
            if end==plan["end"]:
                rules=read(ROOT/"configs/s9_sdk_convergence.json")
                series=[json.loads(line) for line in (train_dir/"learner_metrics.jsonl").read_bytes().splitlines()]
                store(out/(arm+"_loss_trend.json"),trends(series,end-6*rules["mean_window"],rules))
    store(out/"completed.json",dict(plan=file_pin(protocol),progress=file_pin(out/"progress.json"),jobs=file_pin(jobs.ledger)))


if __name__=="__main__":
    main()
