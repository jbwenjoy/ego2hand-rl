"""Preregister and stage previously unused complete HO-Cap recordings without running physics."""
from pathlib import Path
import json,sys,shutil,threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np,yaml
from select_scan_minimax import sha,write
from stage_scan_blind import fetch,CAMERAS
import compare_deodorant_depth_table as dt

ROOT=Path("runs/critical_enriched_v1"); DATA=ROOT/"source"
read=lambda p:json.loads(p.read_bytes())
entries=[Path(x) for x in (ROOT/"inventory.txt").read_text(encoding="utf-8-sig").splitlines()]
base_dirs=[]
for p in entries:
 if p.name=="poses_o.npy" and p.parents[2] not in base_dirs:base_dirs.append(p.parents[2])
 if p.name=="cleaned_mesh_10000.obj" and p.parents[2] not in base_dirs:base_dirs.append(p.parents[2])
# Index only the members we actually request per archive.
indices={}; index_lock=threading.Lock()
import struct,zlib
def get(key,names):
 names=list(dict.fromkeys(names))
 for name in names:
  dst=DATA/name
  if dst.exists():continue
  for bd in base_dirs:
   if (bd/name).is_file():
    dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(bd/name,dst);break
 with index_lock:
  if key not in indices:
   indices[key]={r[0]:r[1:] for r in read(fetch.index_file(key))}
 index=indices[key];need=[]
 for name in names:
  size,compressed,offset,crc,method=index[name];dst=DATA/name
  if dst.exists():
   b=dst.read_bytes()
   if len(b)!=size or zlib.crc32(b)!=crc:raise ValueError("cached CRC "+name)
  else:need.append((offset,compressed,name,size,crc,method))
 if need:
  need.sort();remote=fetch.rr.RangeFile(key);i=0
  while i<len(need):
   j=i+1;start=need[i][0]
   while j<len(need) and need[j][0]+need[j][1]-start<4*1024**2 and need[j][0]-need[j-1][0]-need[j-1][1]<160000:j+=1
   end=min(remote.size,need[j-1][0]+need[j-1][1]+4096)
   buf=remote._read_range(start,end-1)
   for offset,length,name,size,crc,method in need[i:j]:
    k=offset-start;nl,extra=struct.unpack_from("<HH",buf,k+26);assert buf[k:k+4]==b"PK\x03\x04" and buf[k+30:k+30+nl].decode()==name
    k+=30+nl+extra;b=buf[k:k+length]
    if method==8:b=zlib.decompress(b,-15)
    assert len(b)==size and zlib.crc32(b)==crc
    dst=DATA/name;dst.parent.mkdir(exist_ok=True,parents=True);dst.write_bytes(b)
   i=j
 return [DATA/n for n in names]

def catalog():
 used=set()
 for p in entries:
  if p.name=="export.json":
   try:used.add(read(p)["original_sequence"])
   except (ValueError,KeyError):pass
 # Include old posthoc or forecast windows even when no parquet was retained.
 for old in [Path("runs/critical_pose_blind_v1/supplement/lock.json")]:
  for row in read(old)["cases"]:used.add(row["case"]["sequence"])
 return sorted([s for s in read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"] if s["sequence"] not in used],key=lambda s:s["sequence"])

def stage(scene):
 seq=scene["sequence"];key=seq.split("/")[0];dest=ROOT/"scenes"/seq.replace("/","_");dest.mkdir(exist_ok=True,parents=True)
 if (dest/"table.json").exists():return
 meta=yaml.safe_load(get(key,[seq+"/meta.yaml"])[0].read_bytes());poses=np.load(get("poses",[seq+"/poses_o.npy"])[0]); frames=[0,(poses.shape[1]-1)//2,poses.shape[1]-1]
 for cam in CAMERAS:
  get(key,[f"{seq}/{cam}/depth_{i:06}.png" for i in frames])
  get("labels",[f"{seq}/{cam}/label_{i:06}.npz" for i in frames])
 try:coef,fits=dt.estimate(seq,frames)
 except (ValueError,RuntimeError) as e:
  write(dest/"table.json",dict(ok=False,error=str(e),frames=frames));return
 write(dest/"table.json",dict(ok=True,coeff=coef.tolist(),fits=fits,frames=frames));print("table",seq,flush=True)

def main():
 ROOT.mkdir(exist_ok=True);fetch.configure();dt.DATA=DATA
 scenes=catalog();old=read(Path("runs/critical_pose_blind_v1/frozen.json"))
 protocol=dict(sequences=scenes,band_hash=sha(Path("runs/critical_pose_blind_v1/band_lock.json")),hashes=old["hashes"],source="All complete HO-Cap recordings with no previously exported object motion, including supplementary experiments. Fixed world table estimated using the original two cameras at first/middle/last frame of recording; source-only depth rejection recorded. Asset selection, ring screen, 4/4 trigger and 5/5 pass unchanged.",
 enrollment="Entire source recording searched. Object lift >20mm for >=4 frames, reaching >=40mm, >=50mm object excursion and >=3 source hand-proximity samples <=10mm during lift. Select pre-/post-lift stationary 7-frame windows within 90 frames, detached tips >=30mm, first pose within 15mm of fitted table, source peak <=5mm/5deg. Rank nearest qualifying time to lift/release, at most one triggering segment per phase per lift. No overlapping windows for an object. Cap 2 per phase per object-recording and 4 per phase per asset across recordings, aim up to 20 per phase. Select solely on source plus 4<=max(mm,deg)<=5. Lock all initial and exact decisions before training stepping.")
 f=ROOT/"frozen.json"
 if f.exists():assert read(f)==protocol
 else:write(f,protocol)
 assert all(sha(Path(p))==v for p,v in protocol["hashes"].items())
 # Use verified calibration from the official archives before concurrent per-record work.
 extrinsics=set()
 for s in scenes:extrinsics.add(yaml.safe_load(get(s["sequence"].split("/")[0],[s["sequence"]+"/meta.yaml"])[0].read_bytes())["extrinsics"])
 get("calibration",[f"calibration/extrinsics/{k}" for k in extrinsics]+[f"calibration/intrinsics/{cam}.yaml" for cam in CAMERAS])
 def stage_or_record_missing(s):
  try:stage(s)
  except KeyError as e:
   dest=ROOT/"scenes"/s["sequence"].replace("/","_")
   write(dest/"table.json",dict(ok=False,error="missing required official archive member: "+str(e)))
 with ThreadPoolExecutor(6) as pool:list(pool.map(stage_or_record_missing,scenes))
 print("registered",len(scenes),flush=True)

if __name__=="__main__":main()

