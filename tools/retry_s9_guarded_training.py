"""Repeat the historical S9 training segment through the production pre-replay check."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

from heldout_teacher_health import inspect_actor
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.strict_json import write_json


def run(out,bulk):
    original=Path("runs/s9_sdk_convergence_v1")
    jobs=json.loads((original/"jobs.json").read_bytes())
    parent,=[j for j in jobs if j["job"]=="warm_1171968_train" and j["status"]=="completed"]
    pins=json.loads((original/"warm_920832_resume.json").read_bytes())
    for pin in pins.values():verify_file_pin(pin)
    cmd=list(parent["command"])
    assert Path(cmd[cmd.index("--resume-state")+1])==Path(pins["state"]["path"])
    assert Path(cmd[cmd.index("--resume-replay")+1])==Path(pins["replay"]["path"])
    cmd[cmd.index("--out")+1]=str(bulk.resolve())
    cmd.append("--capture-failure-substeps")
    out.mkdir(parents=True,exist_ok=False)
    runtime=Path("src/supermimic_research/runtime")
    write_json(out/"inputs.json",dict(command=cmd,original_job=parent["receipt"],restored=pins,
        implementation=[file_pin(p) for p in (runtime/"flash_transition_guard.py",runtime/"flash_multiref_checkpoint.py",
            runtime/"flash_failure_capture.py",Path("tools/run_wuji_multiref_flashsac.py"))]))
    start=perf_counter()
    with (out/"training.log").open("x") as log:
        code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
    incident=bulk/"first_bad_transition"
    if incident.is_dir():
        if code==0:raise ValueError("Training continued after a recorded invalid batch")
        shutil.copytree(incident,out/"first_bad_transition")
        report=json.loads((incident/"report.json").read_bytes())
        if "capture_error" in report:raise RuntimeError(report["capture_error"])
        outcome=dict(outcome="rejected",environment_steps_before=report["environment_steps_before"],
                     attempted_steps_end=report["attempted_steps_end"],bad_worlds=report["bad_worlds"],
                     evidence=file_pin(out/"first_bad_transition/report.json"))
    elif code==0:
        result=json.loads((bulk/"result.json").read_bytes())
        health=inspect_actor(bulk/"checkpoints/policy_1171968.safetensors")
        assert result["per_reference_collected_steps_this_process"]==251136 and health["usable"]
        outcome=dict(outcome="no_incident",checked_steps=result["per_reference_collected_steps_this_process"],
            end=result["learner_steps"],health=health,result=file_pin(bulk/"result.json"))
    else:
        raise RuntimeError(f"Training process exited {code} without guard evidence; see {out/'training.log'}")
    write_json(out/"outcome.json",dict(**outcome,exit_code=code,elapsed_s=perf_counter()-start))
    print(outcome["outcome"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--bulk",type=Path,required=True)
    a=p.parse_args();run(a.out,a.bulk)
