"""Freeze the three source-stage contracts using original RGB endpoints and two depth views."""
import json
from pathlib import Path

from evaluate_flash_wuji_quality import resolved_pin
from fetch_heldout_depth_frames import fetch
from freeze_hocap_source_stages import freeze, support_evidence
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def main():
    cohort = Path("runs/sdk_shared_cohort_table_v2")
    data = Path("runs/sdk_hand12_data_audit_v1/source")
    rules = Path("configs/hocap_holdout_source_qualification_v1.json")
    for folder in sorted((cohort / "heldout").iterdir()):
        prep = json.loads((folder / "prepared.json").read_bytes())
        manifest = json.loads(resolved_pin(prep["export"]).read_bytes())
        original = resolved_pin(manifest["raw_source"])
        source = json.loads(original.read_bytes())
        seq = source["sequence"]
        meta = folder / "source_review.json"
        source.update(role="evaluation after recipe freeze", freeze=manifest["frozen_recipe"],
                      endpoint_image_pins=[file_pin(data/seq/"hololens_kv5h72"/f"color_{i:06}.jpg")
                                           for i in source["frames"]])
        source["source_poses"]=file_pin(resolved_pin(source["source_poses"]))
        source["geometry"]["source"]=file_pin(resolved_pin(source["geometry"]["source"]))
        write_json(meta,source)
        fetch(meta,rules,data,Path("runs/ego_retarget_goal_review_v1/hocap"),
              Path("runs/phase2_source_selection_v1/archive_urls.yaml"), folder/"depth_intake.json")
        if (folder/"stages/contract.json").exists():
            continue
        evidence=support_evidence(meta,rules,data,True,folder/"endpoint_evidence")
        freeze(meta,evidence,rules,folder/"stages",original)
        contract=json.loads((folder/"stages/contract.json").read_bytes())
        print(seq,contract["eligibility"],flush=True)


if __name__=="__main__":
    main()
