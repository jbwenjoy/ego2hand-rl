"""Apply frozen phase-two pilot fits to independent equal-start development branches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fit_phase2_local_dynamics import LocalModel, ROOT, evaluate, read_groups
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def main(args):
    config=json.loads(args.config.read_bytes())
    split=json.loads((ROOT/config["split"]).read_bytes())
    torch.set_num_threads(2)
    run=json.loads((args.fits/"inputs.json").read_bytes())
    if (run["protocol"]["sha256"]!=file_pin(args.config)["sha256"] or
        run["runner"]["sha256"]!=file_pin(Path(__file__).with_name("fit_phase2_local_dynamics.py"))["sha256"]):
        raise ValueError("Fit protocol or model code changed")
    received=json.loads((args.branches/"inputs.json").read_bytes())
    if received["subject"] in split["training_subjects"]+split["new_final_holdout"]:
        raise ValueError("Development scoring only")
    count={}
    for frame in received["frames"]:
        with np.load(args.branches/f"frame_{frame:04d}.npz") as a:
            loads=a["contacts"][:,:,:,0]
            count[frame]=dict(any_loaded=bool(np.any(loads>.01)),zero_loaded=bool(np.any(loads[0]>.01)),
                              peak_hand_N=float(loads.max()))
    result=[]
    for privileged in (False,True):
        groups=read_groups(args.branches,privileged)
        for width in split["diagnostic_protocol"]["widths"]:
            for seed in split["diagnostic_protocol"]["model_seeds"]:
                path=args.fits/f"priv{int(privileged)}_w{width}_seed{seed}.pt"
                checkpoint=torch.load(path,map_location="cpu",weights_only=True)
                scale=checkpoint["scales"]
                net=LocalModel(len(scale[0]),len(scale[3]),width)
                net.load_state_dict(checkpoint["params"])
                rows=evaluate(net.eval(),groups,scale,config["ranking_noise_floor_mm"])
                for row in rows:
                    row.update(count[row["frame"]])
                result.append(dict(privileged=privileged,width=width,seed=seed,checkpoint=file_pin(path),rows=rows))
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output,dict(evaluator=file_pin(__file__),fit_inputs=file_pin(args.fits/"inputs.json"),
        branches=file_pin(args.branches/"inputs.json"),frames=[file_pin(args.branches/f"frame_{f:04d}.npz")
        for f in received["frames"]],results=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fits",type=Path)
    p.add_argument("branches",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--config",type=Path,default=ROOT/"configs/phase2_local_fit_v1.json")
    main(p.parse_args())
