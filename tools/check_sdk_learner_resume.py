"""Restore a paired native learner and replay, and attempt one real update on CPU."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from flash_chord.configuration import instantiate_typed
from flash_chord.objectives.config import OBJECTIVE_TERM_NAMES
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.flash_sac import learner as native
from flash_chord.training.flash_sac.checkpoint import restore_learner_checkpoint, training_checkpoint
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.network import Actor, Critic
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def check(directory, steps, output):
    if jax.default_backend()!="cpu":
        raise ValueError("Resume check requires an isolated CPU process")
    state=directory/f"state_{steps}.safetensors"
    replay=directory/f"replay_{steps}.safetensors"
    meta=read_checkpoint_metadata(state)
    saved=checkpoint_config(meta)
    cfg=instantiate_typed(OmegaConf.create(saved["training"]),TrainingConfig)
    schema=json.loads((directory.parent/"critic_schema.json").read_bytes())
    names=tuple(x["name"] for x in schema["context"]["blocks"])
    action_dim=schema["action"]["dimension"]
    learner,_=native.create_learner(cfg,jnp.zeros((cfg.world_count,schema["observation"]["dimension"])),
        jnp.zeros((cfg.world_count,schema["context"]["dimension"])),action_dim=action_dim,
        objective_term_count=len(OBJECTIVE_TERM_NAMES),critic_context_names=names,device=jax.devices("cpu")[0])
    learner,_=restore_learner_checkpoint(state,learner,replay_path=replay)
    before=int(learner.global_update_step)
    rows=int(learner.replay.size)
    if int(learner.environment_steps)!=steps or rows<cfg.replay.minimum_size:
        raise ValueError("Restored step or replay size mismatch")
    dtype=jnp.dtype(cfg.compute_dtype) if cfg.mixed_precision else jnp.float32
    actor=Actor(action_dim=action_dim,config=cfg.network,dtype=dtype)
    lo,hi=cfg.reward_normalization.value_support
    critic=Critic(value_min=lo,value_max=hi,config=cfg.network,dtype=dtype)
    opt=native._create_adam(cfg)
    weights=jnp.asarray(cfg.curriculum.stages[int(meta["curriculum_stage"])].weights_for(OBJECTIVE_TERM_NAMES),dtype=jnp.float32)
    dt=jnp.asarray(1/saved["sim"]["fps"],dtype=jnp.float32)
    @jax.jit
    def update(s):
        nxt,metrics=native._optimizer_attempt(s,native._zero_metrics(),weights,dt,actor,critic,opt,cfg,
                                              bool(cfg.mixed_precision and dtype==jnp.float16))
        return training_checkpoint(nxt),metrics
    result,metrics=update(learner)
    finite=all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves((result,metrics)))
    after=int(result.global_update_step)
    write_json(output,dict(state=file_pin(state),replay=file_pin(replay),environment_steps=steps,replay_rows=rows,
               update_before=before,update_after=after,all_finite=bool(finite),isolated=True))
    if not finite or after!=before+1:
        raise ValueError("Native attempt failed to produce a finite optimizer step")
    print(steps,rows,before,after,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("steps",type=int)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    check(a.directory,a.steps,a.report)
