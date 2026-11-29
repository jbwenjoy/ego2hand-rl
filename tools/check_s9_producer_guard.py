"""Replay original, unaggregated S9 transitions through the production collection hook on CPU."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from safetensors import safe_open

from flash_chord.configuration import instantiate_typed
from flash_chord.objectives.config import OBJECTIVE_TERM_NAMES
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.learner import Transition, create_learner
from flash_chord.training.flash_sac.replay import ReplayInsert, insert_replay
from supermimic_research.learning.flash_imagination_hook import ImaginationHook
from supermimic_research.runtime.flash_multiref_checkpoint import SharedRunHook, parameter_hash
from supermimic_research.runtime.flash_transition_guard import RejectedTransition
from supermimic_research.strict_json import write_json


def pending_batch(path, step):
    """Chronologically adjacent pending slots contain terminal and post-reset data separately."""
    with safe_open(str(path), framework="np") as reader:
        def field(index):
            return reader.get_tensor(f"state.{index:04d}")
        assert int(reader.metadata()["user.environment_steps"]) == step
        assert field(16).item() == 2
        i = int(field(17).item())
        j = (i+1) % 2
        obs, action, terms, terminated, truncated, nxt, ctx, next_ctx = [
            field(k)[i].copy() for k in range(8,16)]
        post, post_ctx = field(8)[j].copy(), field(14)[j].copy()
    continuing = ~(terminated | truncated)
    np.testing.assert_array_equal(nxt[continuing], post[continuing])
    np.testing.assert_array_equal(next_ctx[continuing], post_ctx[continuing])
    return dict(observation=obs, critic_context=ctx, action=action, objective_terms=terms,
                terminated=terminated, truncated=truncated, next_observation=nxt,
                next_critic_context=next_ctx, post_reset_observation=post, post_reset_critic_context=post_ctx)


def transition(row):
    ignored = ("observation","critic_context")
    # Logging-only auxiliaries are not present in the replay file.
    return Transition(**{k:jnp.asarray(v) for k,v in row.items() if k not in ignored},
                      episode_reference_progress=jnp.zeros(len(row["action"])),
                      termination_diagnostics=jnp.zeros((len(row["action"]),0)))


def first_incident(path,out,learner,weights,dt):
    """Also exercise the earliest identifiable S9 transition as an isolated lane."""
    with safe_open(str(path),framework="np") as archive:
        def row(key,slot):
            return archive.get_tensor(f"state.{key:04d}")[slot:slot+1].copy()
        # The three-step window starting at phase 25 ends at finite phase
        # 28. The following three starts share one terminal successor and
        # the next current observation is the post-reset state. Therefore the
        # window starting at phase 28 terminates on its first action, so its
        # reward terms are un-discounted single-step terms.
        np.testing.assert_array_equal(row(5,32531),row(0,33107))
        np.testing.assert_array_equal(row(7,32531),row(6,33107))
        assert not row(3,32531).item()
        for slot in (32723,32915,33107):
            assert row(3,slot).item() and not row(4,slot).item()
            np.testing.assert_array_equal(row(5,slot),row(5,33107))
        assert round(row(6,33107)[0,3]*154)==28 and row(6,33299)[0,3]==0
        obs,act,rew,term,trunc,nxt,ctx,next_ctx=[row(i,33107) for i in range(8)]
        raw=dict(observation=obs,action=act,objective_terms=rew,terminated=term,truncated=trunc,
            next_observation=nxt,critic_context=ctx,next_critic_context=next_ctx,
            post_reset_observation=row(0,33299),post_reset_critic_context=row(6,33299))
    out.mkdir()
    hook=SharedRunHook(None,fingerprint="S9 earliest attributable terminal: original lane 147",out=out,worlds=1)
    def forbidden(*args):
        raise AssertionError("Invalid terminal unexpectedly entered consumer")
    try:
        hook(forbidden,learner.replace(observation=jnp.asarray(obs),critic_context=jnp.asarray(ctx),
             environment_steps=jnp.int32(0)),transition(raw),weights,dt)
    except RejectedTransition:
        pass
    else:
        raise AssertionError("First original bad terminal was missed")
    assert not (out/"initial_learner.json").exists()
    with np.load(out/"first_bad_transition"/"transition.npz",allow_pickle=False) as saved:
        for field,value in raw.items():
            np.testing.assert_array_equal(saved[field],value)
            assert saved[field].dtype==value.dtype and saved[field].tobytes()==value.tobytes()
    return dict(original_world=147,fixture_world=0,original_source_frame=839,original_vector_steps_end=1086720,
                isolated_row=33107,expected_terminal_obs_nonfinite=int((~np.isfinite(nxt)).sum()),
                expected_terminal_context_nonfinite=int((~np.isfinite(next_ctx)).sum()),first_call_aborted_before_initialization=True)


def run(directory, out):
    if jax.default_backend()!="cpu":
        raise ValueError("Use the CPU diagnostic environment")
    out.mkdir(parents=True,exist_ok=False)
    steps=(1004544,1088256)
    paths=[directory/f"replay_{step}.safetensors" for step in steps]
    clean,bad=[pending_batch(p,step) for p,step in zip(paths,steps,strict=True)]
    assert all(np.isfinite(v).all() for v in clean.values()) and clean["terminated"].any()
    bad_mask=~np.isfinite(bad["next_observation"]).all(1)
    np.testing.assert_array_equal(np.flatnonzero(bad_mask),[147])
    assert bad["terminated"][147] and not bad["truncated"][147]
    assert np.isfinite(bad["post_reset_observation"]).all()
    meta=read_checkpoint_metadata(directory/f"policy_{steps[-1]}.safetensors")
    conf=checkpoint_config(meta)
    training=instantiate_typed(OmegaConf.create(conf["training"]),TrainingConfig)
    training=replace(training,replay=replace(training.replay,capacity=768,minimum_size=192))
    names=json.loads((directory.parent/"critic_schema.json").read_bytes())["context"]["blocks"]
    learner,_=create_learner(training,jnp.asarray(clean["observation"]),jnp.asarray(clean["critic_context"]),
        action_dim=clean["action"].shape[1],objective_term_count=len(OBJECTIVE_TERM_NAMES),
        critic_context_names=tuple(r["name"] for r in names),device=jax.devices("cpu")[0])
    weights=jnp.asarray(training.curriculum.stages[int(meta["curriculum_stage"])].weights_for(OBJECTIVE_TERM_NAMES),jnp.float32)
    dt=jnp.float32(1./conf["sim"]["fps"])
    directory_out=out/"hook"
    directory_out.mkdir()
    aux=ImaginationHook(training,history=8)
    hook=SharedRunHook(aux,fingerprint="S9 archived pending batch",out=directory_out,worlds=192)
    native_calls=0
    def consume(current,tr,*runtime):
        nonlocal native_calls
        native_calls+=1
        payload=ReplayInsert(observation=current.observation,critic_context=current.critic_context,**{
            k:getattr(tr,k) for k in ("action","objective_terms","terminated","truncated","next_observation","next_critic_context")})
        return current.replace(replay=insert_replay(current.replay,payload))
    # Three forwards show that the true finite terminal is retained even in
    # the committed three-step replay. Each uses the same archived one-step fixture.
    for _ in range(3):
        learner=hook(consume,learner,transition(clean),weights,dt)
    jax.block_until_ready(learner.replay)
    assert native_calls==3 and aux.collected==3
    assert int(learner.replay.pending.size)==2 and int(learner.replay.size)==192
    np.testing.assert_array_equal(learner.replay.storage.terminated[:192],clean["terminated"])
    np.testing.assert_array_equal(learner.replay.storage.next_observation[:192],clean["next_observation"])
    np.testing.assert_array_equal(aux.state.history.next_observation[:3],np.stack([clean["next_observation"]]*3))
    learner=learner.replace(observation=jnp.asarray(bad["observation"]),critic_context=jnp.asarray(bad["critic_context"]),
                            environment_steps=jnp.int32(steps[-1]-2*192))
    before_native=parameter_hash(learner.replay)
    before_aux=parameter_hash(aux.state)
    try:
        hook(consume,learner,transition(bad),weights,dt)
    except RejectedTransition:
        pass
    else:
        raise AssertionError("Bad true-terminal row was accepted")
    assert native_calls==3 and aux.collected==3
    assert before_native==parameter_hash(learner.replay) and before_aux==parameter_hash(aux.state)
    failure=directory_out/"first_bad_transition"
    report=json.loads((failure/"report.json").read_bytes())
    assert report["bad_worlds"]==[147]
    with np.load(failure/"transition.npz",allow_pickle=False) as recorded:
        for name,value in bad.items():
            actual=recorded[name]
            np.testing.assert_array_equal(actual,value,err_msg=name)
            assert actual.dtype==value.dtype and actual.tobytes()==value.tobytes(), name
        np.testing.assert_array_equal(recorded["objective_weights"],weights)
        np.testing.assert_array_equal(recorded["bad_worlds"],[147])
    pins=[]
    for path in paths:
        with path.open("rb") as f:pins.append(dict(path=str(path),sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    first=first_incident(paths[-1],out/"first_incident",learner,weights,dt)
    write_json(out/"report.json",dict(inputs=pins,scope="Archived producer-boundary test, no simulator or policy update",
        first_incident=first,
        committed_rows=192,pending_vector_transitions=2,aux_ring_batches=3,
        finite_terminal_worlds=np.flatnonzero(clean["terminated"]).tolist(),
        rejected_bad_lane=147,bad_next_observation_entries=int((~np.isfinite(bad["next_observation"][147])).sum()),
        bad_next_context_entries=int((~np.isfinite(bad["next_critic_context"][147])).sum()),
        native_calls_after_rejection=native_calls,aux_calls_after_rejection=aux.collected,native_replay_hash_preserved=before_native,
        aux_history_and_parameters_hash_preserved=before_aux,first_scene_report=str(failure/"report.json"),
        full_input_arrays_equal_including_nans=True,archived_batch_step_start=steps[-1]-384,archived_batch_step_end=steps[-1]-192))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.checkpoints,a.out)
