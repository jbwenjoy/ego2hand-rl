"""Summarize matched three-control candidate rankings by source phase, asset and seed."""
import argparse
from pathlib import Path
import json
import numpy as np

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def phases(ref):
    with np.load(ref) as f:
        height=f["object_body_position"][:,0,2]-f["object_body_position"][0,0,2]
    moving=np.flatnonzero(height>=.10*height.max())
    high=np.flatnonzero(height>=.85*height.max())
    return np.select([np.arange(len(height))<t for t in (moving[0],high[0],high[-1]+1,moving[-1]+1)],
                     ["approach","lift","hold","lower"],default="place_release")


def summarize(study):
    result=[]
    inputs=[]
    for name in ("s4","fresh_offline","fresh_preloaded_source"):
        scores_path=study/(name+".json")
        inputs.append(file_pin(scores_path))
        scores=json.loads(scores_path.read_bytes())
        branch=Path(scores["branches"]["path"])
        meta=json.loads(branch.read_bytes())
        path=Path(meta["reference"]["path"].replace("/mnt/d/","D:/"))
        labels=phases(path)
        for model in scores["results"]:
            for phase in np.unique(labels):
                rows=[r for r in model["rows"] if labels[r["frame"]]==phase]
                responses=[v for r in rows for v in r["responses"]]
                complete=[r for r in rows if all(r[k] is not None for k in ("zero_mm2","selected_mm2","oracle_mm2"))]
                result.append(dict(source=meta["reference_sequence"],seed_kind=meta["seed_kind"],phase=phase,
                    privileged=model["privileged"],width=model["width"],seed=model["seed"],n_starts=len(rows),
                    resolved_pairs=len(responses),positive_direction=sum(r["cosine"]>0 for r in responses),
                    median_cosine=np.median([r["cosine"] for r in responses]) if responses else None,
                    median_magnitude_ratio=np.median([r["magnitude_ratio"] for r in responses]) if responses else None,
                    scoreable_choices=len(complete),
                    gain_over_zero_mm=np.mean([np.sqrt(r["zero_mm2"])-np.sqrt(r["selected_mm2"]) for r in complete]) if complete else None,
                    regret_to_oracle_mm=np.mean([np.sqrt(r["selected_mm2"])-np.sqrt(r["oracle_mm2"]) for r in complete]) if complete else None))
    return dict(scored_inputs=inputs,tool=file_pin(__file__),rows=result,
        scope="Matched native complete three-step pulse pairs; native displacement span >0.05 mm. Source-height phase tags are descriptive. Seeds share physical starts. No independent population confidence interval.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.study))
