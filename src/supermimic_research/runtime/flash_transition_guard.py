"""Reject and preserve the first invalid vector transition before either learner consumes it."""
from datetime import datetime, timezone
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from supermimic_research.artifacts import file_pin


class RejectedTransition(FloatingPointError):
    """The complete vector batch was withheld from n-step replay and the world model."""
    recoverable = False
    evidence = None


def _fields(learner, transition):
    return dict(observation=learner.observation, critic_context=learner.critic_context,
                action=transition.action, objective_terms=transition.objective_terms,
                terminated=transition.terminated, truncated=transition.truncated,
                next_observation=transition.next_observation, next_critic_context=transition.next_critic_context,
                post_reset_observation=transition.post_reset_observation,
                post_reset_critic_context=transition.post_reset_critic_context)


def _reward(terms, weights, dt):
    return dt * jnp.einsum("wt,t->w", terms, weights)


@jax.jit
def _valid(batch, weights, dt):
    # Transfer a single boolean on the ordinary path, before donation of the learner buffers.
    checks = [jnp.all(jnp.isfinite(value)) for value in batch.values()]
    checks.append(jnp.all(jnp.isfinite(_reward(batch["objective_terms"], weights, dt))))
    return jnp.all(jnp.stack(checks))


def _write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


class ProducerTransitionGuard:
    def __init__(self, out, worlds, source_fingerprint, references=()):
        self.out = Path(out)
        self.worlds = worlds
        self.fingerprint = source_fingerprint
        self.references = tuple(references)
        self.on_failure = None
        self.number_incidents = False
        self.incident_count = 0

    def check(self, learner, tr, weights, dt):
        batch = _fields(learner, tr)
        if bool(_valid(batch, weights, dt)):
            return

        # Only the failure path copies full vectors to host. Keep terminal and
        # post-reset snapshots separately, including the original NaN/Inf bits.
        arrays = {k: np.asarray(v) for k, v in batch.items()}
        arrays["one_step_reward"] = np.asarray(_reward(tr.objective_terms, weights, dt))
        bad_mask = np.zeros(self.worlds, dtype=bool)
        bad_fields = {}
        for k, value in arrays.items():
            invalid = ~np.isfinite(value)
            if invalid.any():
                rows = np.flatnonzero(invalid.reshape(self.worlds, -1).any(axis=1))
                bad_mask[rows] = True
                bad_fields[k] = dict(count=int(invalid.sum()), worlds=rows.tolist(),
                                     example_indices=np.argwhere(invalid)[:16].tolist())
        bad = np.flatnonzero(bad_mask)
        arrays.update(objective_weights=np.asarray(weights), frame_dt=np.asarray(dt), bad_worlds=bad)
        for k in ("objective_weights","frame_dt"):
            invalid=~np.isfinite(arrays[k])
            if invalid.any():
                bad_fields[k]=dict(count=int(invalid.sum()),global_field=True,
                                   example_indices=np.argwhere(invalid)[:16].tolist())
        for name in ("episode_reference_progress", "termination_diagnostics"):
            value = getattr(tr, name, None)
            if value is not None:
                arrays[name] = np.asarray(value)

        self.incident_count += 1
        label = "first_bad_transition"
        if self.number_incidents and self.incident_count>1:
            label = f"bad_transition_{self.incident_count:03d}"
        directory = self.out/label
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise RejectedTransition(f"Invalid transition; previous evidence retained at {directory}") from exc
        archive = directory/"transition.npz"
        partial = directory/"transition.partial"
        with partial.open("xb") as f:
            np.savez_compressed(f, **arrays)
        partial.replace(archive)
        before = int(learner.environment_steps)
        report = dict(created_utc=datetime.now(timezone.utc).isoformat(), source_fingerprint=self.fingerprint,
                      world_count=self.worlds, environment_steps_before=before, attempted_steps_end=before+self.worlds,
                      bad_worlds=bad.tolist(), bad_fields=bad_fields, archive=archive.name, archive_pin=file_pin(archive),
                      successor_semantics="next_* = pre-reset terminal-aware; post_reset_* = next policy input",
                      policy="reject entire vector before n-step insertion, reward normalization, auxiliary learning and optimizer updates")
        refs = self.references
        env_path = self.out/"environment.json"
        if not refs and env_path.is_file():
            refs = json.loads(env_path.read_bytes()).get("reference_shards", ())
        report["affected_references"] = []
        base = 0
        for ref in refs:
            count = int(ref["worlds"])
            local = bad[(base<=bad)&(bad<base+count)]-base
            if len(local):
                report["affected_references"].append(dict(sequence=ref["sequence"], parquet=ref["parquet"],
                    first_world=base, local_worlds=local.tolist()))
            base += count
        if getattr(learner,"replay",None) is not None:
            for prefix, state in (("replay",learner.replay),("pending",getattr(learner.replay,"pending",None))):
                for key in ("size","write_index"):
                    if hasattr(state,key):
                        report[f"{prefix}_{key}_before"] = int(getattr(state,key))
        if hasattr(learner,"global_update_step"):
            report["optimizer_step_before"] = int(learner.global_update_step)
        path = directory/"report.json"
        _write_json(path, report)
        if self.on_failure is not None:
            try:
                self.on_failure(directory, bad)
            except Exception as exc:
                report["capture_error"] = f"{type(exc).__name__}: {exc}"
                _write_json(path, report)
                raise RejectedTransition(f"Invalid transition at {before}; extra capture failed, core evidence: {directory}") from exc
        error = RejectedTransition(f"Invalid transition at {before}, worlds {bad.tolist()}; evidence: {directory}")
        error.evidence = directory
        error.recoverable = (self.on_failure is not None and len(bad)==1 and
                             bool(arrays["terminated"][bad[0]]) and
                             set(bad_fields)<= {"next_observation","next_critic_context","objective_terms","one_step_reward"})
        raise error
