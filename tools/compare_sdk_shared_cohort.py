"""Costed, paired single-reference adaptation and independent held-out rollouts."""
import argparse
from pathlib import Path
from time import sleep
import sys

from run_phase2_final_comparison import Jobs, read, store, ROOT
from heldout_teacher_health import inspect_actor
from supermimic_research.artifacts import file_pin


def wait_for_shared(directory, receipt=None):
    receipt=receipt or directory/"result.json"
    if receipt.is_file():
        return
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv=cmdline.read_bytes().decode().split("\0")
            if "tools/run_wuji_multiref_flashsac.py" not in argv or "--out" not in argv:
                continue
            proc=cmdline.parent
            workdir=(proc/"cwd").resolve(strict=True)
            if (workdir/argv[argv.index("--out")+1]).resolve()!=directory:
                continue
            started=(proc/"stat").read_text().rsplit(")",1)[1].split()[19]
        except (OSError,UnicodeError):
            continue
        print(f"Waiting for shared trainer PID {proc.name}",flush=True)
        while not receipt.is_file():
            try:
                status=(proc/"stat").read_text().rsplit(")",1)[1].split()
            except FileNotFoundError:
                break
            if status[19]!=started or status[0]=="Z":
                break
            sleep(5)
        break
    if not receipt.is_file():
        raise RuntimeError(f"Missing shared training artifact {receipt}; inspect the training job")


def main(mode, shared_folder):
    plan_file=ROOT/"configs/sdk_shared_pick_place_budget.json"
    plan=read(plan_file)
    cohort=ROOT/"runs/sdk_shared_cohort_table_v2"
    out=ROOT/"runs/sdk_shared_comparison_v2"
    if mode=="compare":
        wait_for_shared(shared_folder)
    out.mkdir(exist_ok=True)
    jobs=Jobs(out)
    source=read(ROOT/"runs/s9_sdk_training_pair_v1/plan.json")
    base=source["training_template"]
    upstream=Path(base[base.index("--upstream")+1])
    frozen=Path(read(ROOT/"runs/s9_hand_stiffness_rollouts_v2/baseline/report.json")["policy"]["path"])
    profile=plan["contact_profile"]
    models=out/"unused_by_actor"
    scoring=out/"scoring.json"
    scoring_cfg=dict(read(ROOT/"configs/phase2_online_development.json"),sim_profile=profile,report_sdk_tip_tracking=True)
    store(scoring,scoring_cfg)
    targets=[]
    for obj,seq,_,_ in read(ROOT/plan["split"])["heldout"]:
        folder=cohort/"heldout"/seq.replace("/","_")
        parquet,=folder.rglob("data.parquet")
        target=parquet.resolve()
        manifest=target.with_name("export.json")
        targets.append((obj,target,read(manifest)["sequence"],folder/"stages/contract.json"))
    for obj,reference,_,_ in targets:
        device="cpu" if mode=="passive-cpu" else "cuda:0"
        folder=out/"{attempt}"
        jobs.run(obj+"_force_"+device.split(":")[0],[sys.executable,"-u","tools/validate_flash_wuji_contact_force.py",
                 "--parquet",reference,"--checkpoint",frozen,"--sim-profile",profile,"--contact-ms","6",
                 "--corrected-only","--device",device,"--warp-cache",upstream.parent/"cache/warp","--out",folder],
                 folder/"report.json",gpu=device!="cpu")
    if mode=="passive-cpu":
        return
    trained=read(shared_folder/"result.json")
    if trained["learner_steps"]!=plan["shared_native_steps"]:
        raise ValueError("Shared pretraining budget mismatch")
    shared=shared_folder/"checkpoints"/f"policy_{trained['learner_steps']}.safetensors"
    if not inspect_actor(shared)["usable"]:
        raise ValueError("Shared pretraining produced an unusable actor")
    cold=ROOT/"runs/s9_sdk_training_pair_v1/cold_zero.safetensors"
    # Score all untouched targets before any target-specific optimizer updates.
    batches=[(target,[0]) for target in targets]
    batches.extend((target,plan["target_budgets"][1:]) for target in targets)
    for (obj,reference,sequence,stage),budgets in batches:
        force=all(row["passed"] for device in ("cpu","cuda")
                  for row in read(next(Path(j["receipt"]["path"]) for j in reversed(jobs.rows)
                                       if j["job"]==obj+"_force_"+device and j["status"]=="completed"))["rows"])
        for arm,initial in (("cold",cold),("shared",shared)):
            for steps in budgets:
                if steps==0:
                    actor=initial
                else:
                    label=f"{obj}_{arm}_train"
                    folder=out/"{attempt}"
                    cmd=base.copy()
                    for key,value in {"--parquet":reference,"--out":folder,"--checkpoint-every":plan["target_budgets"][1],
                                    "--steps":plan["target_budgets"][-1],"--curriculum-horizon-steps":plan["target_budgets"][-1]}.items():
                        cmd[cmd.index(key)+1]=str(value)
                    cmd[next(i for i,v in enumerate(cmd) if v.startswith("sim._target_="))]="sim._target_="+profile
                    if arm=="shared":
                        cmd.extend(["--adapt-from-actor",str(shared)])
                    trained_path=jobs.run(label,cmd,folder/"result.json",gpu=True)
                    actor=trained_path.parent/"checkpoints"/f"policy_{steps}.safetensors"
                label=f"{obj}_{arm}_{steps}_eval"
                if not inspect_actor(actor)["usable"]:
                    store(out/(label+"_nonfinite.json"),dict(qualified=False,steps=steps,health=inspect_actor(actor)))
                    continue
                binding=out/(label+"_binding.json")
                store(binding,dict(actor_sha256=file_pin(actor)["sha256"],sequence=sequence,methods=["actor"],
                      parquet_sha256=file_pin(reference)["sha256"],stage_path=str(stage),
                      stage_sha256=file_pin(stage)["sha256"],force_validated=force,steps=steps,stream=arm,freeze=file_pin(plan_file)))
                folder=out/"{attempt}"
                jobs.run(label,[sys.executable,"-u","tools/run_phase2_online_development.py","--config",scoring,
                         "--protocol",ROOT/plan["quality"],"--parquet",reference,"--models",models,"--checkpoint",
                         actor,"--out",folder,"--formal-binding",binding],folder/"actor_result.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["passive-cpu","compare"])
    p.add_argument("--shared-folder",type=Path,default=ROOT/"runs/sdk_shared_train_v2")
    args=p.parse_args()
    main(args.mode,args.shared_folder.resolve())
