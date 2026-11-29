"""Exercise the failure-only CUDA writer on a real physical step with an injected boundary fault."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import jax.numpy as jnp
import numpy as np
import warp as wp
from omegaconf import OmegaConf

from supermimic_research.runtime.flash_failure_capture import install_failure_capture
from supermimic_research.runtime.flash_multiref import MultiReferenceEnv,build_native_shard,scan_extents_m
from supermimic_research.runtime.flash_transition_guard import ProducerTransitionGuard,RejectedTransition
from supermimic_research.strict_json import write_json


def main(tranche,out,cache):
    cfg=OmegaConf.create(json.loads((tranche/"environment.json").read_bytes()))
    parquet=Path(cfg.reference_shards[0].parquet)
    wp.config.kernel_cache_dir=str(cache)
    wp.set_device("cuda:0")
    shard,_=build_native_shard(cfg,parquet,worlds=2,capture=True)
    env=MultiReferenceEnv([shard],[scan_extents_m(parquet)])
    capture=install_failure_capture(env)
    shard.env.reset(frame_id=0)
    obs=jnp.concatenate((jnp.asarray(shard.env.observation.numpy().reshape(2,-1)),env.extent_by_world),axis=-1)
    ctx=jnp.asarray(shard.env.critic_context.numpy().reshape(2,-1))
    action=jnp.zeros((2,26),dtype=jnp.float32)
    output=env.step(action)
    terminal=output.terminal_observation
    assert bool(jnp.all(jnp.isfinite(terminal))) and bool(jnp.all(jnp.isfinite(output.terminal_critic_context)))
    tr=SimpleNamespace(action=action,objective_terms=output.objective_terms,
        next_observation=terminal.at[1,0].set(jnp.nan),next_critic_context=output.terminal_critic_context,
        post_reset_observation=output.observation,post_reset_critic_context=output.critic_context,
        terminated=output.terminated,truncated=output.truncated)
    learner=SimpleNamespace(observation=obs,critic_context=ctx,environment_steps=0)
    out.mkdir(parents=True,exist_ok=False)
    guard=ProducerTransitionGuard(out,2,"fixture-not-an-actual-training-failure")
    guard.on_failure=capture
    try:guard.check(learner,tr,jnp.ones(tr.objective_terms.shape[-1]),jnp.float32(1/30))
    except RejectedTransition:pass
    else:raise AssertionError("Expected deliberate fault to be rejected")
    incident=out/"first_bad_transition"
    report=json.loads((incident/"report.json").read_bytes())
    assert report["bad_worlds"]==[1] and "capture_error" not in report
    with np.load(incident/"shard_0/substeps.npz") as f:
        counts=f["contact_counts"]
        assert counts.shape==(40,1)
        assert len(f["contact_geom_ids"])==np.minimum(counts,64).sum()
        assert len(f["contact_geom_ids"])>0 and np.all(f["contact_lane"]==1)
        assert np.isfinite(f["qacc"]).all() and f["qacc"].shape[:2]==(40,1)
        assert np.isfinite(f["contact_position"]).all()
        np.testing.assert_array_equal(f["before_warmstart"][1:],f["qacc_warmstart"][:-1])
        assert np.isfinite(f["contact_signed_distance_m"]).all()
        n=len(f["contact_geom_ids"])
    write_json(out/"verified.json",dict(artificial_fault=True,field="next_observation[1,0]",raw_simulator_finite=True,
        rejected_world=1,substeps=40,packed_contacts=n,counts_and_warmstart_verified=True))
    print("Verified captured contact rows:",n)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("tranche","out","cache"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();main(a.tranche,a.out,a.cache)
