"""Load the first published set and independently replay its first training demonstration."""
import argparse
import sys
from pathlib import Path

from compare_sdk_shared_cohort import wait_for_shared
from run_phase2_final_comparison import ROOT, Jobs, read, store
from supermimic_research.artifacts import file_pin


def main(requested_steps=None,training=None):
    plan=read(ROOT/"configs/sdk_shared_pick_place_budget.json")
    budget=requested_steps or plan["shared_checkpoints_every"]
    if budget % plan["shared_checkpoints_every"] or not 0<budget<=plan["shared_native_steps"]:
        raise ValueError("Select a scheduled shared checkpoint")
    training=training or ROOT/"runs/sdk_shared_train_v2"
    saved=training/"checkpoints"
    wait_for_shared(training,saved/f"paired_{budget}.json")
    out=ROOT/("runs/sdk_shared_first_checkpoint_check_v1" if budget==plan["shared_checkpoints_every"]
             else f"runs/sdk_shared_checkpoint_check_{budget}_v1")
    out.mkdir(exist_ok=True)
    jobs=Jobs(out)
    folder=out/"{attempt}"
    health=jobs.run("checkpoint_health",[sys.executable,"-u","tools/audit_flash_checkpoint_finiteness.py",
                     "--checkpoints",saved,"--out",folder],folder/"report.json")
    snapshot,=[s for s in read(health)["snapshots"] if s["step"]==budget]
    pair=read(saved/f"paired_{budget}.json")
    if any(f["bad_leaf_count"] or f["checkpoint_set_id"]!=pair["checkpoint_set_id"] for f in snapshot["files"].values()):
        raise ValueError("First shared checkpoint failed numerical or pairing checks")
    obj,seq,_,_=read(ROOT/plan["split"])["training"][0]
    source=ROOT/"runs/sdk_shared_cohort_table_v2/training"/seq.replace("/","_")
    parquet,=source.rglob("data.parquet")
    actor=saved/f"policy_{budget}.safetensors"
    config=out/"dev_score.json"
    store(config,dict(methods=["actor"],contact_ms=6,sim_profile=plan["contact_profile"], horizon=3,
                      actor_sha256=file_pin(actor)["sha256"],sequence=read(parquet.with_name("export.json"))["sequence"]))
    jobs.run("seen_demo",[sys.executable,"-u","tools/run_phase2_online_development.py","--config",config,
             "--protocol",ROOT/plan["quality"],"--parquet",parquet,"--models",out,"--checkpoint",
             actor,"--out",folder],folder/"actor_result.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int)
    parser.add_argument("--shared-folder",type=Path)
    args=parser.parse_args()
    main(args.steps,args.shared_folder.resolve() if args.shared_folder else None)
