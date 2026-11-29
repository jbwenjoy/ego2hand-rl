import sys,time,runpy
from pathlib import Path
p=Path("runs/critical_enriched_v1");deadline=time.monotonic()+3600
while not (p/"two_stage_lock.json").is_file():
    if time.monotonic()>deadline:raise TimeoutError("primary selection")
    time.sleep(4)
sys.argv=["reserve.py","select"];runpy.run_path(str(p/"reserve.py"),run_name="__main__")
sys.argv=["reserve.py","verify"];runpy.run_path(str(p/"reserve.py"),run_name="__main__")
