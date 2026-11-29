"""Score the verified pre-phase-two Flax dynamics checkpoint on new native action branches."""
import argparse
from itertools import product
import json
from pathlib import Path

from flax import serialization
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.artifacts import file_pin
from supermimic_research.learning.flash_imagination import Dynamics, Scales, predictions
from supermimic_research.strict_json import write_json


def cost(pos, quat, corners, source):
    rotations=Rotation.from_quat(quat.reshape(-1,4),scalar_first=True).as_matrix().reshape(-1,3,3,3)
    points=corners@rotations.swapaxes(-1,-2)+pos[:,:,None,:]
    truth=corners@source[:,:3,:3].transpose(0,2,1)+source[:,None,:3,3]
    return np.square(points-truth).sum(-1).mean((1,2))*1e6


def score(transfer, branches):
    meta=json.loads((transfer/"manifest.json").read_bytes())
    payload=transfer/meta["payload_file"]
    if file_pin(payload)["sha256"]!=meta["payload_sha256"]:
        raise ValueError("Changed legacy dynamics")
    loaded=serialization.msgpack_restore(payload.read_bytes())
    scale=Scales(**{k:jnp.asarray(v) for k,v in loaded["scale"].items()})
    model=Dynamics(len(scale.output_scale))
    run=json.loads((branches/"inputs.json").read_bytes())
    if run["subject"] in (8,9):
        raise ValueError("Development-only comparison")
    parquet=Path(run["parquet"]["path"])
    export=json.loads(parquet.with_name("export.json").read_bytes())
    mesh=next(p for p in parquet.parents if p.name=="assets")/"object_assets"/"hocap"/export["object_id"]/"visual.obj"
    pin,=[x for x in export["asset_pins"] if x["path"].endswith("visual.obj")]
    if file_pin(mesh)["sha256"]!=pin["sha256"]:
        raise ValueError("Changed witness mesh")
    vertices=np.array([s.split()[1:4] for s in mesh.read_text().splitlines() if s.startswith("v ")],float)
    corners=np.array(list(product(*zip(vertices.min(0),vertices.max(0)))))
    rows=[]
    for frame in run["frames"]:
        with np.load(branches/f"frame_{frame:04d}.npz") as z:
            ix=[0,*range(2,len(z["state"]))]
            state=jnp.asarray(z["state"][ix])
            extent=state[:,273:276]
            action=jnp.asarray(z["action"][ix])
            ps,stops=[],[]
            for h in range(3):
                state,_,stop=predictions(model,loaded["model_params"],scale,state,action if h==0 else jnp.zeros_like(action))
                state=state.at[:,273:276].set(extent)
                ps.append(np.asarray(state[:,53:60]))
                stops.append(np.asarray(stop))
            pose=np.stack(ps,1)
            pred=cost(pose[:,:,:3],pose[:,:,3:],corners,z["source_future"])
            choice=int(np.lexsort((pred,(np.stack(stops,1)>=0).any((1,2))))[0])
            active=z["valid"][ix].all(1)&~z["stop"][ix].any((1,2))
            actual=z["next_state"][ix,:,53:60].copy()
            actual[~active]=np.array([0,0,0,1,0,0,0])
            native=cost(actual[:,:,:3],actual[:,:,3:],corners,z["source_future"])
            best=np.flatnonzero(active)[native[active].argmin()] if active.any() else None
            rows.append(dict(frame=frame,choice=choice,oracle=best,selected_mm2=native[choice] if active[choice] else None,
                zero_mm2=native[0] if active[0] else None,oracle_mm2=native[best] if best is not None else None,
                complete=int(active.sum()),any_loaded=bool(z["contacts"][:,:,:,0].max()>.01)))
    return dict(model=file_pin(payload),inputs=file_pin(branches/"inputs.json"),scorer=file_pin(__file__),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("transfer",type=Path)
    p.add_argument("branches",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    write_json(a.output,score(a.transfer,a.branches))
