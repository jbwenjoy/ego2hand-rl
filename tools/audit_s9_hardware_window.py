"""Read only host/WSL event metadata around the archived S9 warm-run failure (Windows entry point)."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PATTERN=re.compile(r"NVRM|\bXid\b|GPU (reset|fault)|uncorrectable|machine.check|hardware.error|\bMCE\b|\bWHEA\b|\bEDAC\b|dxg.*(?:fail|error|fault)|fallen off the bus",re.I)
ESCAPE="misc dxg: dxgk: dxgkio_escape: Ioctl failed: -22"
GPU_QUERY=["/usr/lib/wsl/lib/nvidia-smi","--query-gpu=utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits"]


def read(p):
    return json.loads(p.read_bytes())


def journal(start,end):
    fmt="%Y-%m-%d %H:%M:%S.%f UTC"
    raw=subprocess.run(["journalctl","--utc","--since",start.strftime(fmt),"--until",end.strftime(fmt),
        "--no-pager","-o","json"],capture_output=True,text=True,check=True)
    return [json.loads(l) for l in raw.stdout.splitlines() if l.startswith("{")]


def guest(lo,hi):
    storage=Path("/home/asus-wsl-24/workspace/supermimic-flashchord-v040/experiments/s9_sdk_convergence_v1/warm_1171968_train_a1")
    events=journal(lo,hi)
    hits=[e for e in events if PATTERN.search(str(e.get("MESSAGE","")))]
    ticks=[int(e["__REALTIME_TIMESTAMP"])/1e6 for e in hits if e["MESSAGE"]==ESCAPE]
    clusters=[]
    for t in ticks:
        if not clusters or t-clusters[-1][-1]>.1:
            clusters.append([])
        clusters[-1].append(t)
    samples=[json.loads(l) for l in (storage/"device.jsonl").read_text().splitlines()]
    # Distinguish a monitoring-side ioctl from an asynchronous failure notification.
    begin=datetime.now(timezone.utc);time.sleep(1.)
    probes=[]
    for _ in range(3):
        t0=datetime.now(timezone.utc)
        res=subprocess.run(GPU_QUERY,capture_output=True,text=True,check=True)
        t1=datetime.now(timezone.utc)
        probes.append({"start":t0,"end":t1,"returncode":res.returncode})
        time.sleep(.25)
    time.sleep(.3)
    test=journal(begin,datetime.now(timezone.utc))
    def escape_count(t0,t1):
        return sum(e["MESSAGE"]==ESCAPE and t0.timestamp()<=int(e["__REALTIME_TIMESTAMP"])/1e6<=t1.timestamp() for e in test)
    return dict(queried_job_window_utc=[lo.isoformat(),hi.isoformat()],events=len(events),boot_ids=sorted({e["_BOOT_ID"] for e in events}),
        matching_event_types=dict(Counter(str(e["MESSAGE"]) for e in hits)),
        ioctl_cluster_size_histogram=dict(Counter(map(len,clusters))),device_monitor_samples=len(samples),
        device_monitor_fields=list(samples[0]),max_gpu_percent=max(r["gpu_percent"] for r in samples),
        power_W_range=[min(r["board_power_W"] for r in samples),max(r["board_power_W"] for r in samples)],
        monitoring_control=dict(command=GPU_QUERY,background_count=escape_count(begin,probes[0]["start"]),
            post_query_log_grace_seconds=.20,
            queries=[dict(start_utc=r["start"].isoformat(),end_utc=r["end"].isoformat(),exit=r["returncode"],
                          matching_messages=escape_count(r["start"],r["end"]+timedelta(seconds=.20))) for r in probes]),
        policy_checkpoint_mtimes_utc={str(n):datetime.fromtimestamp((storage/"checkpoints"/f"policy_{n}.safetensors").stat().st_mtime,timezone.utc).isoformat()
                                      for n in (1004544,1088256,1171968)})


def host(out):
    j,=[r for r in read(ROOT/"runs/s9_sdk_convergence_v1/jobs.json") if r["job"]=="warm_1171968_train"]
    lo,hi=[datetime.fromisoformat(j[k]) for k in ("started_at","ended_at")]
    outer=[lo-timedelta(minutes=10),hi+timedelta(minutes=10)]
    ps=r"""
$lo=[datetimeoffset]::Parse('LOWER').LocalDateTime; $hi=[datetimeoffset]::Parse('UPPER').LocalDateTime
$result=foreach($log in @('System','Application','Microsoft-Windows-Kernel-WHEA/Operational','Microsoft-Windows-Kernel-WHEA/Errors')){
  $x=Get-WinEvent -ListLog $log -ErrorAction Stop
  $old=$null; $new=$null
  if($x.RecordCount -gt 0){
    $old=(Get-WinEvent -LogName $log -Oldest -MaxEvents 1 -ErrorAction Stop).TimeCreated.ToString('o')
    $new=(Get-WinEvent -LogName $log -MaxEvents 1 -ErrorAction Stop).TimeCreated.ToString('o')
  }
  try{$ev=@(Get-WinEvent -FilterHashtable @{LogName=$log;StartTime=$lo;EndTime=$hi} -ErrorAction Stop)}
  catch{if($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*'){throw};$ev=@()}
  [pscustomobject]@{channel=$log;enabled=$x.IsEnabled;retained_count=$x.RecordCount;oldest=$old;newest=$new;
    entries=@($ev|ForEach-Object{[pscustomobject]@{time=$_.TimeCreated.ToString('o');source=$_.ProviderName;id=$_.Id;level=$_.Level}})}
}
ConvertTo-Json -InputObject @($result) -Depth 5
""".replace("LOWER",outer[0].isoformat()).replace("UPPER",outer[1].isoformat())
    logs=json.loads(subprocess.check_output(["pwsh","-NoProfile","-Command",ps],text=True,encoding="utf-8-sig"))
    fields="name,driver_version,pci.bus_id,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total"
    nv=subprocess.check_output(["nvidia-smi","--query-gpu="+fields,"--format=csv,noheader"],text=True).strip()
    wroot=f"/mnt/{ROOT.drive[0].lower()}/"+"/".join(ROOT.parts[1:])
    wr=subprocess.check_output(["wsl","-d","Ubuntu-24.04","--cd",wroot,"--","python3","tools/"+Path(__file__).name,
                                "--guest",lo.isoformat(),hi.isoformat()],text=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(audited_utc=datetime.now(timezone.utc).isoformat(),job=j["job"],job_exit=j["exit_code"],
        windows_query_bounds_utc=[t.isoformat() for t in outer],host_events=logs,nvidia_current=dict(fields=fields,values=nv),
        wsl=json.loads(wr)),ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out",type=Path)
    g.add_argument("--guest",nargs=2)
    a=p.parse_args()
    if a.guest: print(json.dumps(guest(*(datetime.fromisoformat(t) for t in a.guest))))
    else: host(a.out)
