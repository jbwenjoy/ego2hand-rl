"""Matched development training and first-frame qualification probes on two different skills."""
import math
import sys
from pathlib import Path

from run_phase2_final_comparison import Jobs,ROOT,read,store
from supermimic_research.artifacts import file_pin


def main():
    config=ROOT/"configs/multiskill_relation_pilot.json"
    plan=read(config)
    cohort=ROOT/"runs/multiskill_relation_pilot_v1"
    out=ROOT/"runs/multiskill_relation_training_v1";out.mkdir(exist_ok=True)
    jobs=Jobs(out)
    check=read(cohort/"reward_contract_cuda.json")
    expected={"aligned":1.,"stationary":0.,"reversed":-1.,"off_surface":0.,"ungrasped":0.}
    if not all(math.isclose(check["controlled_strokes"][k],v,abs_tol=1e-6) for k,v in expected.items()):
        raise ValueError("CUDA stroke term failed controlled probes")
    refs={}
    for kind,sequence in plan["sources"].items():
        manifest,=(cohort/kind).rglob("export.json")
        record=read(manifest)
        if record["original_sequence"]!=sequence or record["phase_scope"]!="training/development":
            raise ValueError("Wrong development sequence")
        refs[kind]=manifest.with_name("data.parquet")
    template=read(ROOT/"runs/s9_sdk_training_pair_v1/plan.json")["training_template"]
    bulk=Path(template[template.index("--upstream")+1]).parent/"experiments/multiskill_relation_pilot_v1"
    bulk.mkdir(exist_ok=True)
    init=None; results={}; zero_actor=None
    for arm in plan["arms"]:
        label=arm+("_matched_train" if zero_actor is not None else "_train")
        folder=bulk/"{attempt}"
        cmd=template.copy()
        cmd.remove("--evaluation-adaptation")
        for key in ("--shared-initial-state","--parquet"):
            i=cmd.index(key);del cmd[i:i+2]
        for parquet in refs.values():cmd.extend(["--parquet",str(parquet)])
        for key,v in {"--out":folder,"--worlds-per-reference":plan["worlds_each"],"--steps":plan["terminal_budget"],
                      "--checkpoint-every":plan["checkpoint_period"],"--curriculum-horizon-steps":plan["curriculum_horizon"]}.items():
            cmd[cmd.index(key)+1]=str(v)
        cmd[next(i for i,v in enumerate(cmd) if v.startswith("sim._target_="))]="sim._target_=supermimic_research.runtime.phase2_contact.Hand12Carton6Config"
        cmd.extend(["--save-initial-policy","--override","observation._target_=supermimic_research.runtime.flash_relations.RelationTorqueConfig",
                    "--override","observation.contact_position.enabled=false","--override","observation.contact_direction.enabled=false",
                    "--override","+observation.use_relation_reward="+str(arm=="relation_reward").lower()])
        if zero_actor is not None:
            cmd.extend(["--initial-actor",str(zero_actor)])
        result=jobs.run(label,cmd,folder/"result.json",gpu=True)
        training=result.parent
        assert read(result)["learner_steps"]==plan["terminal_budget"]
        identity=read(training/"initial_learner.json")
        if init is None:
            init=identity
            zero_actor=training/"policy_0.safetensors"
        elif identity!=init:raise ValueError("Initial actors/critics or counters differ")
        results[arm]={}
        for kind,parquet in refs.items():
            scores=[]
            for at in (0,plan["checkpoint_period"],plan["terminal_budget"]):
                ckpt=training/"policy_0.safetensors" if at==0 else training/"checkpoints"/f"policy_{at}.safetensors"
                base=[sys.executable,"-u","tools/eval_multiskill_relation_pilot.py","--actor",ckpt,"--parquet",parquet]
                dest=out/"{attempt}"
                if at==0 and arm==plan["arms"][0]:
                    jobs.run(kind+"_direct",[*base,"--zero-residual","--out",dest],dest/"result.json")
                score=jobs.run(f"{arm}_{kind}_{at}",[*base,"--out",dest],dest/"result.json")
                scores.append(file_pin(score))
            results[arm][kind]=scores
    store(out/"completed.json",dict(protocol=file_pin(config),results=results,ledger=file_pin(jobs.ledger)))


if __name__=="__main__": main()
