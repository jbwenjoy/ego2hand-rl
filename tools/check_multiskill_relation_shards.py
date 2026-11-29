"""Check joined pick/brush layouts, compiled support planes and per-world reference lookup."""
import argparse
from pathlib import Path
import json
import numpy as np
import mujoco
import warp as wp
from omegaconf import OmegaConf

from materialize_hocap_flashchord import materialize
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from supermimic_research.runtime.flash_multiref import build_native_shard,MultiReferenceEnv,scan_extents_m
from supermimic_research.strict_json import write_json


def isolated_strokes(device):
    from supermimic_research.runtime.flash_relation_reward import _score
    names=("aligned","stationary","reversed","off_surface","ungrasped")
    n=len(names); dt=1/30
    ref=np.zeros((1,72),np.float32);ref[0,60:62]=1;ref[0,69]=.1
    after=np.zeros((n,6,3),np.float32)
    before=after.copy();before[:,5,0]=np.array([-.1,0,.1,-.1,-.1])*dt
    load=np.ones((n,7),np.float32);load[3,5]=0;load[4,6]=0
    def array(values,dtype=wp.float32):
        return wp.array(values,dtype=dtype,device=device)
    native=array(np.full(n,.7,np.float32))
    terms=wp.zeros(n*3,dtype=wp.float32,device=device)
    score=array(np.full(n,.7*dt,np.float32))
    wp.launch(_score,dim=n,device=device,inputs=[array(np.zeros(n,np.int32),wp.int32),array(ref),1,array(before,wp.vec3),
        array(after,wp.vec3),array(load),1.,dt,native,1,array([1.,2.,4.])],outputs=[terms,score])
    values=terms.numpy().reshape(n,3)
    np.testing.assert_allclose(values[:,2],[1,0,-1,0,0],atol=1e-6)
    np.testing.assert_allclose(score.numpy(),dt*(values@np.array([1.,2.,4.])),atol=1e-6)
    return dict(zip(names,values[:,2].tolist()))


def check(device):
    import jax.numpy as jnp
    root=Path(__file__).resolve().parents[1]
    pilot=root/"runs/multiskill_relation_pilot_v1"
    actor=json.loads((root/"runs/s9_torque_observation_v1/torque_920832_eval_a1/inputs.json").read_bytes())["actor"]
    config=checkpoint_config(read_checkpoint_metadata(actor["path"]))
    config["env"]["observation"]["_target_"]="supermimic_research.runtime.flash_relations.RelationTorqueConfig"
    config["env"]["observation"]["use_relation_reward"]=True
    cfg=OmegaConf.create(config)
    rows=[];shards=[];extents=[];tables=[]
    wp.set_device(device)
    for kind in ("pick","brush"):
        folder=pilot/kind
        manifest,=folder.rglob("export.json")
        if device=="cpu" and not (folder/"loader.json").is_file():
            write_json(folder/"loader.json",materialize(manifest))
        parquet=manifest.with_name("data.parquet")
        shard,_=build_native_shard(cfg,parquet,worlds=2,capture=device.startswith("cuda"))
        env=shard.env
        with np.load(manifest.with_name("source_relations.npz")) as z:
            ref=z["features"].reshape(env.reference.num_frames,72)
        md=env.solver.mj_model;d=mujoco.MjData(md)
        # CPU template coordinates for the first world of this replicated shard.
        mujoco.mj_forward(md,d)
        table,=[i for i in range(md.ngeom) if md.geom_bodyid[i]==md.body("support").id]
        normal=d.geom_xmat[table].reshape(3,3)[:,2]
        phy=json.loads(manifest.read_bytes())["physics"]
        n=np.array(phy["table"]["unit_normal"]);h=phy["table"]["z_intercept_m"]
        np.testing.assert_allclose(normal,n,rtol=0,atol=2e-6)
        plane_offset=float(d.geom_xpos[table]@n+md.geom_size[table,2])
        np.testing.assert_allclose(plane_offset,h*n[2],rtol=0,atol=2e-6)
        if kind=="brush":assert abs(n[1])>.005
        env.reset(reset_frame=wp.array([env.reference.num_frames-2,8],dtype=wp.int32,device=env.device))
        np.testing.assert_array_equal(env.observation.numpy().reshape(2,-1)[:,-72:],ref[env.timestep.numpy()])
        rows.append(dict(kind=kind,frames=len(ref),table_normal=normal.tolist(),offset_m=plane_offset,
                         relation_sha256=env.solver.wuji_conditioning["source_relations_sha256"]))
        shards.append(shard);extents.append(scan_extents_m(parquet));tables.append(ref)
    joined=MultiReferenceEnv(shards,extents)
    assert joined.observation_dim==242
    assert joined.objective_term_names[-2:]==("digit_object_relation","tool_surface_progress")
    selective=[False,False]
    for _ in range(3):
        previous=[s.env.timestep.numpy().copy() for s in shards]
        tr=joined.step(jnp.zeros((4,26)))
        terms=np.asarray(tr.objective_terms)
        assert np.isfinite(terms).all() and np.all(terms[:2,-1]==0)
        for i,(shard,ref) in enumerate(zip(shards,tables)):
            sl=slice(i*2,i*2+2)
            np.testing.assert_array_equal(np.asarray(tr.observation)[sl,-75:-3],ref[shard.env.timestep.numpy()])
            terminal=np.asarray(tr.terminal_observation)[sl,-75:-3]
            reset=shard.env.episode_step.numpy()==0
            if reset[0] and not reset[1] and previous[i][0]>=len(ref)-2:
                selective[i]=True
                np.testing.assert_array_equal(terminal[0],ref[-1])
            for j in range(2):
                allowed=ref[previous[i][j]:min(previous[i][j]+2,len(ref))]
                if not any(np.array_equal(terminal[j],candidate) for candidate in allowed):
                    raise ValueError("Incorrect terminal source phase")
    assert all(selective)
    write_json(pilot/f"reward_contract_{device.split(':')[0]}.json",dict(rows=rows,worlds=4,
               observation=joined.policy_schema,terms=joined.objective_term_names,values=terms[:,-2:].tolist(),
               finite_transition=True,terminal_lookup_verified=True,mixed_auto_reset=selective,controlled_strokes=isolated_strokes(device)))
    print(device,rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("device");check(p.parse_args().device)
