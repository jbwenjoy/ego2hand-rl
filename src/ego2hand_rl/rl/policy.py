"""Export and load inference artifacts independently of a training runner."""

from dataclasses import asdict
import json
from pathlib import Path

import torch

from ego2hand_rl.utils.artifacts import member_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json


SCHEMA = "ego2hand.policy.v1"


def export_policy(actor, env, cfg, job, run: Path) -> dict:
    """Export the deterministic actor with its learned observation normalization."""
    contract = env.policy_contract()
    folder = run / "policy"
    folder.mkdir()
    model = folder / "actor.pt"
    module = torch.jit.script(actor.as_jit().to("cpu").eval())
    module.save(str(model))
    manifest = folder / "policy.json"
    write_json(manifest, dict(
        schema=SCHEMA, task=job.task.name, policy_interface=job.task.policy_interface,
        contract=contract, normalization="embedded_in_actor", task_config=asdict(cfg.task),
        seed=cfg.seed, training_inputs=job.inputs, actor=member_pin(model),
    ))
    return member_pin(manifest)


def read_policy(folder: Path) -> dict:
    manifest = json.loads((folder / "policy.json").read_bytes())
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported exported policy schema")
    return manifest


def load_policy(folder: Path, manifest: dict, contract: dict, device: str):
    if manifest["contract"] != contract:
        raise ValueError("Policy observations, joint targets or control period differ from this environment")
    model = verify_file_pin({**manifest["actor"], "path": folder / "actor.pt"})
    return torch.jit.load(str(model), map_location=device).eval()
