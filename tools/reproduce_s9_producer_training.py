"""Retry the archived training segment; stop BEFORE the first nonfinite transition reaches SAC."""
import argparse
import json
from collections import deque
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
from replay_s9_nan_origin import DeviceCapture
from supermimic_research.runtime import flash_multiref
from supermimic_research.strict_json import write_json


class RecordedFailure(Exception):
    pass


def main(out,bulk):
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path("runs/s9_sdk_convergence_v1/jobs.json").read_bytes())
    job,=[j for j in config if j["job"]=="warm_1171968_train" and j["status"]=="completed"]
    cmd=list(job["command"])
    assert cmd[2].endswith("run_wuji_multiref_flashsac.py")
    cmd[cmd.index("--out")+1]=str(bulk.resolve())
    start=920832
    write_json(out/"inputs.json",dict(parent=job["receipt"],command=cmd,initial_step=start,
        scope="Independent instrumented CUDA training repeat, unchanged stored 920832 learner and replay, fresh physical process. No change to historical checkpoint or filtering of samples."))
    native=flash_multiref.run_shared_training
    current=start
    def watched(joined,training,**kwargs):
        env=joined.shards[0].env
        observer=DeviceCapture(env,None)
        observer.install()
        old=joined.step
        recent=deque(maxlen=6)
        def check(action):
            nonlocal current
            obs=env.observation.numpy().reshape(env.world_count,-1).copy()
            ctx=env.critic_context.numpy().reshape(env.world_count,-1).copy()
            frames=env.timestep.numpy().copy()
            raw=np.asarray(action).copy()
            step=old(action)
            current+=env.world_count
            term=np.asarray(step.terminal_observation);cc=np.asarray(step.terminal_critic_context)
            post=np.asarray(step.observation)
            invalid=~np.isfinite(term).all(1)|~np.isfinite(cc).all(1)|~np.isfinite(raw).all(1)|~np.isfinite(obs).all(1)
            recent.append(dict(frame=frames,obs=obs,ctx=ctx,action=raw,terminal=term.copy(),next_ctx=cc.copy(),post=post.copy()))
            if invalid.any():
                bad=np.flatnonzero(invalid);lane=int(bad[0]);snap={}
                for k,buf in observer.buffers.items():
                    snap[k]=buf.numpy().reshape(40,env.world_count,-1)[:,lane,:].copy()
                snap.update({"history_"+k:np.stack([item[k][lane] for item in recent]) for k in recent[-1]})
                np.savez_compressed(out/"first_bad_substeps.npz",**snap)
                first={k:int(np.flatnonzero(~np.isfinite(a).all(1))[0]) for k,a in snap.items() if not k.startswith("history") and not np.isfinite(a).all()}
                write_json(out/"result.json",dict(reproduced=True,step=current,lane=lane,bad_lanes=bad.tolist(),source_local_frame=int(frames[lane]),
                    current_finite=bool(np.isfinite(obs[lane]).all()),action_finite=bool(np.isfinite(raw[lane]).all()),
                    post_reset_finite=bool(np.isfinite(post[lane]).all()),first_bad_substeps=first,
                    terminated=bool(np.asarray(step.terminated)[lane]),truncated=bool(np.asarray(step.truncated)[lane])))
                raise RecordedFailure
            if (current-start)%(192*100)==0:
                print("checked",current,flush=True)
            return step
        joined.step=check
        return native(joined,training,**kwargs)
    with patch.object(flash_multiref,"run_shared_training",watched):
        sys.argv=cmd[2:]
        try:runpy.run_path(cmd[2],run_name="__main__")
        except RecordedFailure:return
    assert current==1171968
    write_json(out/"result.json",dict(reproduced=False,last=current,checked_environment_steps=current-start))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--bulk",type=Path,required=True)
    a=p.parse_args();main(a.out,a.bulk)
