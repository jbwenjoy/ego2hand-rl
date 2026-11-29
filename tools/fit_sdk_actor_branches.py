"""Fit the predeclared three-step action-response ensemble on shared-training sources."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from fit_phase2_local_dynamics import LocalModel, evaluate, loss, pack, read_groups, scales
from phase2_rollout_model import export
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def fit(plan_path, collection, output):
    plan=json.loads(plan_path.read_bytes())
    split=json.loads(Path(plan["split"]).read_bytes())
    train,check,receipts=[],[],[]
    for _,seq,_,_ in split["training"]:
        folder=collection/seq.replace("/","_")
        receipt=json.loads((folder/"inputs.json").read_bytes())
        if receipt["config"]["sha256"]!=file_pin(plan_path)["sha256"] or receipt["reference_sequence"]!=seq:
            raise ValueError("Unexpected source in dynamics collection")
        if not (folder/"completed.json").exists():
            raise ValueError("Dynamics collection still incomplete")
        groups=read_groups(folder,False)
        if not groups:
            raise ValueError("No matched starting states on "+seq)
        train.extend(g for i,g in enumerate(groups) if i%5!=4)
        check.extend(g for i,g in enumerate(groups) if i%5==4)
        receipts.append(file_pin(folder/"inputs.json"))
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    data=pack(train)
    scale=scales(data)
    for seed in plan["seeds"]:
        start=monotonic()
        torch.manual_seed(seed)
        net=LocalModel(len(scale[0]),len(scale[3]),plan["width"])
        opt=torch.optim.Adam(net.parameters(),lr=plan["learning_rate"])
        rng=torch.Generator().manual_seed(seed)
        for _ in range(plan["updates"]):
            ids=torch.randint(len(train),(plan["batch_start_groups"],),generator=rng)
            error=loss(net,{k:v[ids] for k,v in data.items()},scale,plan["response_difference_weight"])
            if not torch.isfinite(error): raise FloatingPointError("Nonfinite world-model fit")
            opt.zero_grad()
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        checkpoint=output/f"priv0_w{plan['width']}_seed{seed}.pt"
        torch.save(dict(params=net.state_dict(),scales=scale),checkpoint)
        export(checkpoint,output,collection/split["training"][0][1].replace("/","_"))
        quality=evaluate(net,check,scale,.05)
        write_json(checkpoint.with_suffix(".json"),dict(seed=seed,seconds=monotonic()-start,
            checkpoint=file_pin(checkpoint),portable=file_pin(checkpoint.with_suffix(".npz")),
            train_groups=len(train),diagnostic_groups=len(check),ranking=quality,inputs=receipts))
        print(seed,len(train),len(check),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","collection","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    fit(a.plan.resolve(),a.collection.resolve(),a.output.resolve())
