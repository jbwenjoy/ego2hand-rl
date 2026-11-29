"""Portable CPU inference for the frozen non-privileged contact6 model."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit


def linear(x, weights, name):
    return x @ weights[name+".weight"].T + weights[name+".bias"]


def rollout(weights, state, actions, context):
    x=np.broadcast_to(state,(len(actions),len(state))).copy()
    poses,stops=[],[]
    for step in range(actions.shape[1]):
        inp=np.concatenate(((x-weights["scale0"])/weights["scale1"],actions[:,step],
            np.broadcast_to((context[step]-weights["scale3"])/weights["scale4"],(len(x),context.shape[-1]))),axis=1)
        h=linear(inp,weights,"input")
        h=h*expit(h)
        n=(h-h.mean(axis=1,keepdims=True))/np.sqrt(h.var(axis=1,keepdims=True)+1e-5)
        n=n*weights["residual.0.weight"]+weights["residual.0.bias"]
        v=linear(n,weights,"residual.1")
        h=h+linear(v*expit(v),weights,"residual.3")
        x=x+linear(h,weights,"delta")*weights["scale2"]
        poses.append(x[:,53:60])
        stops.append(linear(h,weights,"stop")[:,0])
    return np.stack(poses,axis=1),np.stack(stops,axis=1)


def export(pt, directory, group):
    import torch
    from fit_phase2_local_dynamics import LocalModel, pack, read_groups, unroll
    data=torch.load(pt,map_location="cpu",weights_only=True)
    scale=data["scales"]
    net=LocalModel(len(scale[0]),len(scale[3]),data["params"]["input.weight"].shape[0])
    net.load_state_dict(data["params"])
    weights={key:val.numpy() for key,val in data["params"].items()}
    weights.update({f"scale{i}":s.numpy() for i,s in enumerate(scale)})
    for g in read_groups(group,False):
        with torch.no_grad():
            p,s=unroll(net,pack([g]),scale)
        pose,stop=rollout(weights,g["x"][0,0].astype("f4"),g["action"].astype("f4"),g["exog"][0].astype("f4"))
        np.testing.assert_allclose(pose,p[0,:,:,53:60].numpy(),atol=3e-5,rtol=2e-5)
        np.testing.assert_allclose(stop,s[0].numpy(),atol=3e-4,rtol=2e-5)
    directory.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(directory/(pt.stem+".npz"),**weights)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("group",type=Path)
    p.add_argument("checkpoints",nargs="+",type=Path)
    args=p.parse_args()
    for checkpoint in args.checkpoints:
        export(checkpoint,args.directory,args.group)
