"""Development-only paired action-response fits and prospective candidate selection."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


ROOT = Path(__file__).resolve().parents[1]


def local_pin(pin):
    path = Path(pin["path"])
    if not path.is_file() and str(pin["path"]).startswith("D:"):
        path = Path("/mnt/d") / str(pin["path"])[3:].replace("\\","/")
    if not path.is_file() and str(pin["path"]).startswith("/mnt/d/"):
        path = Path("D:/" + pin["path"][7:])
    if file_pin(path)["sha256"] != pin["sha256"]:
        raise ValueError(f"Changed input: {path}")
    return path


def read_groups(folder, privileged):
    receipt = json.loads((folder / "inputs.json").read_bytes())
    ref_path = local_pin(receipt["reference"])
    export = json.loads(ref_path.with_name("export.json").read_bytes())
    mesh, = [pin for pin in export["asset_pins"] if pin["path"].endswith("visual.obj")]
    vertices = np.array([s.split()[1:4] for s in local_pin(mesh).read_text().splitlines() if s.startswith("v ")], float)
    corners = np.array(list(product(*zip(vertices.min(0), vertices.max(0)))))
    with np.load(ref_path) as ref:
        absolute_ref = np.column_stack([ref["robot_root_position"],ref["robot_root_wxyz"],
            ref["robot_joint_positions"],ref["object_body_position"][:,0],ref["object_body_wxyz"][:,0]])
    groups = []
    for frame in receipt["frames"]:
        with np.load(folder / f"frame_{frame:04d}.npz") as z:
            # Drop the duplicate zero control after checking independent reconstruction.
            for key in ("state","privileged","next_state","next_privileged","valid","contacts","action","stop"):
                np.testing.assert_array_equal(z[key][0],z[key][1])
            idx = [0, *range(2, len(z["state"]))]
            states = np.concatenate([z["state"][idx,None],z["next_state"][idx]],axis=1)
            priv = np.concatenate([z["privileged"][idx,None],z["next_privileged"][idx]],axis=1)
            x = np.concatenate([states[:,:,:60],states[:,:,94:273],states[:,:,280:286]],axis=-1)
            # 35 local geometric/velocity features plus three previous impulse channels.
            if privileged:
                x = np.concatenate([x,priv[:,:,:38]],axis=-1)
            if "action_path" in z:
                np.testing.assert_array_equal(z["action_path"][0],z["action_path"][1])
                actions = z["action_path"][idx]
            else:
                actions = np.zeros((len(idx),3,26))
                actions[:,0] = z["action"][idx]
            extent = states[0,0,273:276]
            context = []
            for h in range(3):
                # Only the present clock and known next reference are supplied.
                context.append(np.r_[absolute_ref[frame+h+1],extent,states[0,0,276:279],
                    (frame+h)/max(1,len(absolute_ref)-1),
                    np.r_[float(h>0),priv[0,0,39:]] if privileged else []])
            groups.append(dict(x=x, action=actions, exog=np.broadcast_to(context,(len(idx),3,len(context[0]))),
                valid=z["valid"][idx], stop=z["stop"][idx].any(-1), target=z["source_future"], corners=corners,
                frame=frame, subject=receipt["subject"], sequence=receipt["reference_sequence"]))
    return groups


class LocalModel(nn.Module):
    def __init__(self, state_dim, context_dim, width):
        super().__init__()
        self.input = nn.Linear(state_dim + context_dim + 26,width)
        self.residual = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.delta = nn.Linear(width,state_dim)
        self.stop = nn.Linear(width,1)

    def forward(self,x,u,context):
        h = F.silu(self.input(torch.cat((x,u,context),dim=-1)))
        h = h + self.residual(h)
        return self.delta(h), self.stop(h).squeeze(-1)


def pack(groups):
    return {k:torch.tensor(np.stack([g[k] for g in groups]),dtype=torch.float32)
            for k in ("x","action","exog","valid","stop")}


def scales(training):
    valid = training["valid"].bool()
    x = training["x"]
    before, after = x[:,:,:-1][valid], x[:,:,1:][valid]
    context = training["exog"][valid]
    return before.mean(0), before.std(0).clamp_min(.01), (after-before).std(0).clamp_min(.001), context.mean(0), context.std(0).clamp_min(.01)


def unroll(net, batch, scale):
    center, spread, delta_scale, context_center, context_spread = scale
    state = batch["x"][:,:,0]
    states, stops = [], []
    for h in range(3):
        delta, logit = net((state-center)/spread,batch["action"][:,:,h],
                           (batch["exog"][:,:,h]-context_center)/context_spread)
        state = state + delta * delta_scale
        states.append(state)
        stops.append(logit)
    return torch.stack(states,2),torch.stack(stops,2)


def loss(net,batch,scale,weight):
    pred,stop = unroll(net,batch,scale)
    valid = batch["valid"].bool()
    truth = batch["x"][:,:,1:]
    error = ((pred-truth)/scale[2])[valid]
    # First-frame paired pulses differ only in their action. Include both
    # position and orientation sensitivity relative to the zero-control branch.
    pose_err = (pred-truth)[:,:,:,53:60]
    pair_valid = (valid[:,1:] & valid[:,:1])
    paired = ((pose_err[:,1:]-pose_err[:,:1])/scale[2][53:60])[pair_valid]
    return (F.smooth_l1_loss(error,torch.zeros_like(error)) +
            weight*F.smooth_l1_loss(paired,torch.zeros_like(paired)) +
            F.binary_cross_entropy_with_logits(stop[valid],batch["stop"][valid]))


def witness_cost(pose, group):
    rotations = Rotation.from_quat(pose[:,:,3:].reshape(-1,4),scalar_first=True).as_matrix().reshape(-1,3,3,3)
    predicted = group["corners"] @ rotations.swapaxes(-2,-1) + pose[:,:,:3,None].swapaxes(-2,-1)
    reference = group["corners"] @ group["target"][:,:3,:3].transpose(0,2,1) + group["target"][:,None,:3,3]
    return ((predicted-reference)**2).sum(-1).mean((1,2))*1e6


def evaluate(net,groups,scale,resolution):
    with torch.no_grad():
        pred,stop = unroll(net,pack(groups),scale)
    rows = []
    for g,p,s in zip(groups,pred.numpy(),stop.numpy()):
        active = g["valid"].all(1) & ~g["stop"].any(1)
        actual_pose = g["x"][:,1:,53:60].copy()
        # Padded post-terminal orientations are excluded from scoring.
        actual_pose[~active] = actual_pose[0] if active[0] else np.array([0,0,0,1,0,0,0])
        cost = witness_cost(actual_pose,g)
        cost[~active] = np.inf
        model_cost = witness_cost(p[:,:,53:60],g)
        chosen = int(np.lexsort((model_cost,(s>=0).any(1)))[0])
        best = int(cost.argmin())
        responses = []
        for lo in range(1,len(active),2):
            hi=lo+1
            if not (active[lo] and active[hi]):
                continue
            true = actual_pose[hi,-1,:3]-actual_pose[lo,-1,:3]
            est = p[hi,-1,53:56]-p[lo,-1,53:56]
            n, m = np.linalg.norm(true),np.linalg.norm(est)
            if 1000*n > resolution:
                responses.append(dict(cosine=float(est@true/(max(m,1e-12)*n)), magnitude_ratio=float(m/n)))
        def value(i):
            return float(cost[i]) if active[i] else None
        rows.append(dict(frame=g["frame"],subject=g["subject"],sequence=g["sequence"],
            complete=int(active.sum()),choices=len(active),choice=chosen,oracle=best if active.any() else None,
            selected_mm2=value(chosen),zero_mm2=value(0),oracle_mm2=value(best),responses=responses))
    return rows


def main(args):
    config = json.loads(args.config.read_bytes())
    split = json.loads((ROOT/config["split"]).read_bytes())
    seeds = split["diagnostic_protocol"]["model_seeds"]
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=False,parents=True)
    groups_pins = [file_pin(p) for name in config["training"]+config["diagnostic"]
                   for p in sorted((ROOT/name).glob("frame_*.npz"))]
    write_json(args.out/"inputs.json",dict(runner=file_pin(__file__),protocol=file_pin(args.config),
               split=file_pin(ROOT/config["split"]),data=groups_pins,torch=torch.__version__))
    for privileged,width,seed in product((False,True),split["diagnostic_protocol"]["widths"],seeds):
        start=perf_counter()
        train=[g for name in config["training"] for g in read_groups(ROOT/name,privileged)]
        dev=[g for name in config["diagnostic"] for g in read_groups(ROOT/name,privileged)]
        if {g["subject"] for g in train} != set(split["training_subjects"]) or {g["subject"] for g in train}&{g["subject"] for g in dev}:
            raise ValueError("Participant split mismatch")
        torch.manual_seed(seed)
        batch=pack(train)
        scale=scales(batch)
        model=LocalModel(len(scale[0]),len(scale[3]),width)
        optimizer=torch.optim.Adam(model.parameters(),lr=config["learning_rate"])
        sampler=torch.Generator().manual_seed(seed)
        for _ in range(config["updates"]):
            ix=torch.randint(len(train),(config["batch_start_groups"],),generator=sampler)
            objective=loss(model,{k:v[ix] for k,v in batch.items()},scale,config["response_difference_weight"])
            if not torch.isfinite(objective):
                raise FloatingPointError("Invalid fit")
            optimizer.zero_grad()
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        key=f"priv{int(privileged)}_w{width}_seed{seed}"
        torch.save(dict(params=model.state_dict(),scales=scale),args.out/(key+".pt"))
        rows=evaluate(model,dev,scale,config["ranking_noise_floor_mm"])
        write_json(args.out/(key+".json"),dict(privileged=privileged,width=width,seed=seed,
            parameters=sum(p.numel() for p in model.parameters()),elapsed_s=perf_counter()-start,development=rows))
        print(key,round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/phase2_local_fit_v1.json")
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
