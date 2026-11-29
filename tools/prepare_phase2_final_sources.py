"""Pin the Phase 2 inputs and stage both sealed source windows on the Windows IK host."""
import argparse
import json
from pathlib import Path

from stage_frozen_hocap_evaluation import prepare_eval
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


ROOT=Path(__file__).resolve().parents[1]


def prepare(protocol,output):
    plan=json.loads(protocol.read_bytes())
    output.mkdir(parents=True,exist_ok=False)
    records={}
    for subject in plan["subjects"]:
        folder=ROOT/plan["source_selection"]/subject
        metadata=json.loads((folder/"reservation.json").read_bytes())
        bundle=file_pin(folder/"source_window.zip")
        if bundle["sha256"]!=metadata["source_bundle"]["sha256"] or not bundle["sha256"].startswith(plan["expected_bundle_sha_prefix"][subject]):
            raise ValueError(f"Unexpected source package for {subject}")
        records[subject]=dict(original=file_pin(folder/"reservation.json"),bundle=bundle)
    models=[file_pin(x) for x in sorted((ROOT/plan["models"]).glob("*.npz"))]
    if len(models)!=3 or file_pin(ROOT/plan["local_protocol"])["bytes"]==0:
        raise ValueError("Missing local correction inputs")
    freeze=output/"freeze.json"
    write_json(freeze,dict(protocol=file_pin(protocol),subjects=records,local=file_pin(ROOT/plan["local_protocol"]),
        models=models,quality=file_pin(ROOT/"configs/hocap_carton_evaluation.json"),
        stages=file_pin(ROOT/"configs/hocap_holdout_source_qualification_v1.json")))
    for subject,record in records.items():
        folder=output/subject
        folder.mkdir()
        metadata=json.loads(Path(record["original"]["path"]).read_bytes())
        metadata.update(source_bundle=record["bundle"],source_reservation_original=record["original"])
        write_json(folder/"windows_reservation.json",metadata)
        prepare_eval(folder/"windows_reservation.json",freeze,folder/"input")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--protocol",type=Path,default=ROOT/"configs/phase2_final_comparison.json")
    a=p.parse_args()
    prepare(a.protocol,a.output)
