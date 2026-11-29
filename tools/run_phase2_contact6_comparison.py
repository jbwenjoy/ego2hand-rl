"""Run a paired 6 ms CPU backend sensitivity batch from the original 20 ms inputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


ROOT=Path(__file__).resolve().parents[1]
SOURCES=("s1","s3","s4","fresh_offline","fresh_preloaded_source")


def main(args):
    ledger_dir=ROOT/"runs/phase2_contact6_batch_v1"
    ledger_dir.mkdir(exist_ok=False)
    ledger=ledger_dir/"jobs.json"
    jobs=[]
    cfg="configs/phase2_local_fit_contact6_v1.json"
    workspace=f"/mnt/{ROOT.drive[0].lower()}/"+"/".join(ROOT.parts[1:])
    native=["wsl","-d",args.distro,"--cd",workspace,"--","env","CUDA_VISIBLE_DEVICES=-1","JAX_PLATFORMS=cpu",
        "OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",f"PYTHONPATH={workspace}/src",args.flash_python,"-u"]
    local=[sys.executable,"-u"]
    environment={**os.environ,"PYTHONPATH":str(ROOT/"src")}
    def run(label,cmd):
        row=dict(job=label,command=cmd,status="running")
        jobs.append(row)
        write_json(ledger,jobs)
        t=perf_counter()
        with (ledger_dir/(label+".log")).open("x",encoding="utf8") as log:
            completed=subprocess.run(cmd,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
        row.update(status="finished" if completed.returncode==0 else "failed",exit_code=completed.returncode,
                   wall_seconds=perf_counter()-t)
        write_json(ledger,jobs)
        completed.check_returncode()
    for name in SOURCES:
        source=ROOT/f"runs/phase2_branches_{name}_v1/inputs.json"
        info=json.loads(source.read_bytes())
        out=f"runs/phase2_branches_{name}_contact6_v1"
        run("collect_"+name,native+["tools/collect_phase2_contact_branches.py","--config","configs/phase2_carton_split_v1.json",
            "--checkpoint",info["checkpoint"]["path"],"--parquet",info["parquet"]["path"],"--trace",info["trace"]["path"],
            "--subject",str(info["subject"]),"--frames",*map(str,info["frames"]),"--seed-kind",info["seed_kind"],
            "--contact-time-ms","6","--out",out])
    fits="runs/phase2_local_fit_contact6_v1"
    run("fit",local+["tools/fit_phase2_local_dynamics.py","--config",cfg,"--out",fits])
    for name in SOURCES[2:]:
        run("score_"+name,local+["tools/score_phase2_local_fits.py",fits,f"runs/phase2_branches_{name}_contact6_v1",
            f"{fits}/{name}.json","--config",cfg])
    write_json(ledger_dir/"complete.json",dict(ledger=file_pin(ledger),config=file_pin(ROOT/cfg)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flash-python",required=True)
    p.add_argument("--distro",default="Ubuntu-24.04")
    main(p.parse_args())
