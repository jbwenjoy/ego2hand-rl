"""Run the eight short-window action-source combinations on each archived prefix."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json

root=Path(__file__).resolve().parents[1]
planfile=root/"configs/multiskill_channel_factorial.json"
plan=json.loads(planfile.read_bytes())
out=root/"runs/multiskill_channel_factorial_v1"
out.mkdir(exist_ok=True)
script=root/"tools/s9_torque_slip_case.py"
start,end=plan["window"]
cases=list(product(plan["prefixes"],product(plan["levels"],repeat=3)))
lanes=np.array_split(sorted(os.sched_getaffinity(0)),min(4,len(os.sched_getaffinity(0))))


def lane(index):
    for prefix,channels in cases[index::len(lanes)]:
        folder=out/("_".join(str(n) for n in (prefix,*channels)))
        folder.mkdir(exist_ok=True)
        receipt=folder/"result.json"
        if receipt.exists():
            assert json.loads(receipt.read_bytes())["script"]["sha256"]==file_pin(script)["sha256"]
            continue
        command=["taskset","-c",",".join(map(str,lanes[index])),sys.executable,"-u",str(script),
              "--first",str(prefix),"--last",str(plan["suffix"]),"--switch",str(start),"--window-end",str(end),
              "--channel-sources",*map(str,channels),"--offset","0","0","--out",str(folder)]
        with (folder/f"attempt{1+len(list(folder.glob('attempt*.log')))}.log").open("x") as log:
            subprocess.run(command,cwd=root,check=True,stdout=log,stderr=subprocess.STDOUT,
                env={**os.environ,"PYTHONPATH":str(root/"src"),"CUDA_VISIBLE_DEVICES":"-1",
                     "JAX_PLATFORMS":"cpu","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})
        print(folder.name,flush=True)


def main():
    stamp=time.monotonic()
    with ThreadPoolExecutor(len(lanes)) as pool:
        list(pool.map(lane,range(len(lanes))))
    ref,=(root/"runs/wuji_sdk_default_v1/flash").rglob("reference_inputs.npz")
    with np.load(ref) as f: source=f["object_body_position"][:,0]
    rows=[]
    for prefix,channels in cases:
        folder=out/("_".join(str(n) for n in (prefix,*channels)))
        receipt=folder/"result.json"
        r=json.loads(receipt.read_bytes())
        original=root/f"runs/s9_torque_slip_recovery_v1/{prefix}_{prefix}_at0_xy0_0/actor.npz"
        with np.load(original) as old,np.load(folder/"actor.npz") as tr:
            np.testing.assert_array_equal(tr["observations"][:start+1],old["observations"][:start+1])
            np.testing.assert_array_equal(tr["actor_residual_executed"][:start],old["actor_residual_executed"][:start])
            idx,=np.flatnonzero(np.linalg.norm(tr["body_q"][0,:,:3]-source[0],axis=1)<2e-6)
            z=tr["body_q"][:,idx,2]
            loads=tr["substep_contacts"].reshape(-1,40,6).mean(1)[:,1]/(.15*9.81)
            rows.append(dict(prefix=prefix,channels=channels,executed=r["executed"],observed_dz_mm=float(1000*(z[end]-z[start])) if len(z)>end else None,
                source_dz_mm=float(1000*(source[end,2]-source[start,2])),table_load_90_92_bw=loads[90:93].tolist(),
                supported=r["air_supported"],slip=r["air_slip_mm_s"],release=r["release"],strict=r["strict"],
                position_rms_mm=r["metrics"]["prefix_position_rms_mm"],receipt=file_pin(receipt)))
    write_json(out/"factorial.json",dict(protocol=file_pin(planfile),rows=rows,elapsed_s=time.monotonic()-stamp))


if __name__=="__main__": main()
