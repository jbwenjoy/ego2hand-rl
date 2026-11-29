"""Replay archived normalized actions on the training GPU; instrument the original affected lane."""
import argparse
from pathlib import Path
import json

import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from safetensors import safe_open
import warp as wp

from flash_chord.configuration import instantiate_typed
from flash_chord.training.flash_sac.config import TrainingConfig
from supermimic_research.runtime.flash_multiref import build_native_shard
from supermimic_research.runtime.flash_failure_capture import DeviceCapture
from supermimic_research.strict_json import write_json


def read(p):
    return json.loads(p.read_bytes())


def extract(directory,start,end):
    """Committed observations/actions are from the oldest member of a 3-step window."""
    path=directory/f"replay_{end}.safetensors"
    with safe_open(str(path),framework="np") as f:
        get=lambda k:f.get_tensor(f"state.{k:04}")
        cap,worlds=get(0).shape[0],192
        ps,pw,size,wr=[int(get(i).item()) for i in (16,17,18,19)]
        assert ps==2 and size==cap
        n=(end-start)//worlds
        indices=(wr+(np.arange(n-2)[:,None]-(n-2))*worlds+np.arange(worlds))%cap
        pending=(pw+np.arange(2))%2
        def both(k):
            return np.concatenate((get(k)[indices],get(k+8)[pending]),axis=0)
        bad=np.flatnonzero(~np.isfinite(get(5)).all(1))
        return both(1),both(0),both(6),bad,wr


def main(args):
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    start,mid,end=920832,1004544,1088256
    first,second=[extract(args.tranche/"checkpoints",a,b) for a,b in ((start,mid),(mid,end))]
    assert len(first[3])==0 and min(second[3])==32723
    actions,obs,ctx=[np.concatenate([first[i],second[i]]) for i in (0,1,2)]
    lane=int((int(second[3][0])-second[4])%192)
    assert lane==147 and np.isfinite(actions).all()
    # Cross-check the ambiguous two pending rows at the midpoint against the later committed ring.
    with safe_open(str(args.tranche/f"checkpoints/replay_{end}.safetensors"),framework="np") as f:
        for offset in (-2,-1):
            i=(mid-start)//192+offset
            ix=(second[4]+((mid-end)//192+offset+2)*192+np.arange(192))%131072
            np.testing.assert_array_equal(actions[i],f.get_tensor("state.0001")[ix])
    cfg=OmegaConf.create(read(args.tranche/"environment.json"))
    wp.config.kernel_cache_dir=str(args.cache)
    wp.set_device("cuda:0")
    shard,_=build_native_shard(cfg,Path(cfg.reference_shards[0].parquet),worlds=192,capture=True)
    conf=instantiate_typed(cfg.training,TrainingConfig)
    env=shard.env
    # Same reset sequence used by the native training runner on resume.
    shard.set_curriculum(conf.curriculum.stages[0]);shard.reset()
    final=conf.curriculum.stages[conf.curriculum.stage_index(start)]
    shard.set_curriculum(final);shard.reset();shard.set_curriculum(final)
    observer=DeviceCapture(env,lane);observer.install()
    rows=[]; first_bad=None
    for i,action in enumerate(actions):
        observed=env.observation.numpy().reshape(env.world_count,-1)
        cc=env.critic_context.numpy().reshape(env.world_count,-1)
        diff=np.abs(observed[lane]-obs[i,lane,:273])
        frame=int(env.timestep.numpy()[lane])
        result=shard.step(jnp.asarray(action))
        terminal=np.asarray(result.terminal_observation)
        context=np.asarray(result.terminal_critic_context)
        bad=np.flatnonzero(~np.isfinite(terminal).all(1)|~np.isfinite(context).all(1))
        record=dict(step_end=start+(i+1)*192,frame=frame,archived_frame=int(round(154*ctx[i,lane,3])),
            observation_max_error=float(np.nanmax(diff)),exact_current=bool(np.array_equal(observed[lane],obs[i,lane,:273])),
            wrist_error_mm=float(np.linalg.norm(observed[lane,:3]-obs[i,lane,:3])*1000),
            object_error_mm=float(np.linalg.norm(observed[lane,53:56]-obs[i,lane,53:56])*1000),
            joints_normalized_max_error=float(diff[13:33].max()),
            lane_ctx_matches=bool(np.array_equal(cc[lane],ctx[i,lane])),bad_lanes=bad.tolist(),
            done=bool(np.asarray(result.terminated)[lane]),post_reset_finite=bool(np.isfinite(np.asarray(result.observation)[lane]).all()))
        rows.append(record)
        if i==0 or (i+1)%200==0:print(i,record,flush=True)
        if lane in bad:
            snapshot=observer.snapshot()
            record["first_bad_substeps"]={k:int(np.flatnonzero(~np.isfinite(v).all(1))[0]) for k,v in snapshot.items() if not np.isfinite(v).all()}
            np.savez_compressed(out/"bad_native_step.npz",**snapshot,current=observed[lane],action=action[lane],terminal=terminal[lane],terminal_context=context[lane])
            first_bad=record
            break
        if i==len(actions)-1:
            np.savez_compressed(out/"last_native_step.npz",**observer.snapshot())
    write_json(out/"report.json",dict(lane=lane,start=start,last=rows[-1]["step_end"],first_bad=first_bad,
        first_nonfinite_any=next((r for r in rows if r["bad_lanes"]),None),steps_with_matching_frame=sum(r["frame"]==r["archived_frame"] for r in rows),
        first_lane_drift=next((r for r in rows if not r["exact_current"]),None),rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("out","tranche","cache"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
