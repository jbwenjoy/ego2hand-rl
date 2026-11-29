"""Execute the nominal crossover, freeze its choice, then evaluate four held-back perturbations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
from time import monotonic
import numpy as np

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/"configs/s9_torque_slip_recovery.json"
SCRIPT=ROOT/"tools/s9_torque_slip_case.py"


def main():
    plan=json.loads(PLAN.read_bytes())
    out=ROOT/plan["out"]
    out.mkdir(exist_ok=True)
    a,b=plan["checkpoints"]
    controls=[(a,a,0),(b,b,0)]
    cross=[(first,last,t) for first,last in ((a,b),(b,a)) for t in plan["switch_intervals"]]
    cores=sorted(os.sched_getaffinity(0))
    groups=np.array_split(cores,min(4,len(cores)))
    def directory(spec,offset):
        return out/f"{spec[0]}_{spec[1]}_at{spec[2]}_xy{offset[0]}_{offset[1]}"
    def batch(cases):
        def lane(index):
            for spec,offset in cases[index::len(groups)]:
                dest=directory(spec,offset)
                dest.mkdir(exist_ok=True)
                record=dest/"result.json"
                if record.is_file():
                    r=json.loads(record.read_bytes())
                    if r["plan"]["sha256"]!=file_pin(PLAN)["sha256"] or r["script"]["sha256"]!=file_pin(SCRIPT)["sha256"]:
                        raise ValueError("Changed completed case")
                    continue
                args=["taskset","-c",",".join(map(str,groups[index])),sys.executable,"-u",str(SCRIPT),
                      "--out",str(dest),"--first",str(spec[0]),"--last",str(spec[1]),"--switch",str(spec[2]),"--offset",*map(str,offset)]
                attempt=len(list(dest.glob("attempt*.log")))+1
                with (dest/f"attempt{attempt}.log").open("x") as log:
                    proc=subprocess.run(args,cwd=ROOT,env={**os.environ,"PYTHONPATH":str(ROOT/"src"),
                                     "JAX_PLATFORMS":"cpu","CUDA_VISIBLE_DEVICES":"-1","OPENBLAS_NUM_THREADS":"1",
                                     "OMP_NUM_THREADS":"1"},stdout=log,stderr=subprocess.STDOUT)
                proc.check_returncode()
                if not record.is_file():raise RuntimeError("Missing result "+str(dest))
                print(dest.name,flush=True)
        with ThreadPoolExecutor(len(groups)) as pool:
            list(pool.map(lane,range(len(groups))))
    start=monotonic()
    nominal=[(s,(0,0)) for s in controls+cross]
    batch(nominal)
    def result(s,offset):
        return json.loads((directory(s,offset)/"result.json").read_bytes())
    def rank(s):
        r=result(s,(0,0))
        return (int(r["strict"]),int(r["grasp"] and r["release"] and r["executed"]==r["requested"]),
                r["air_supported"],r["executed"],-(r["air_slip_mm_s"] if r["air_slip_mm_s"] is not None else np.inf),
                -r["metrics"]["prefix_position_rms_mm"])
    choice=max(cross,key=rank)
    selection=dict(policy=choice,protocol=file_pin(PLAN),nominal_results=[file_pin(directory(s,(0,0))/"result.json") for s in cross])
    write_json(out/"selection.json",selection)
    perturb=[(s,offset) for offset in plan["offsets_mm"] for s in [*controls,choice]]
    batch(perturb)
    cases=nominal+perturb
    for spec,offset in cases:
        first,last,t=spec
        if first==last:continue
        with np.load(directory(spec,offset)/"actor.npz") as x, np.load(directory((first,first,0),offset)/"actor.npz") as y:
            n=min(t,len(x["observations"]),len(y["observations"]))
            for k in ("joint_q","joint_qd","body_q","body_qd"):np.testing.assert_array_equal(x[k][:n+1],y[k][:n+1])
            for k in ("observations","actor_residual_executed"):np.testing.assert_array_equal(x[k][:n],y[k][:n])
            if n<len(x["observations"]) and n<len(y["observations"]):
                np.testing.assert_array_equal(x["observations"][n],y["observations"][n])
            if n<t:assert len(x["observations"])==len(y["observations"])
    write_json(out/"completed.json",dict(selection=selection,wall_s=monotonic()-start,
               results=[file_pin(directory(s,o)/"result.json") for s,o in cases]))


if __name__=="__main__":
    main()
