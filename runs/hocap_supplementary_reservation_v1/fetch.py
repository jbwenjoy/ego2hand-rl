from pathlib import Path
import concurrent.futures, json, sys, requests, yaml, struct, zlib
HELPERS=Path('runs/ego_retarget_goal_review_v1').resolve()
sys.path.insert(0,str(HELPERS))
import read_hocap_ranges as rr
ROOT=Path('runs/hocap_supplementary_reservation_v1').resolve()
DATA=ROOT/'intake'
CATALOG=Path('runs/hocap_carton_catalog_v1/sequence_objects.json')
LABEL_SOURCE='https://raw.githubusercontent.com/IRVLUTD/HO-Cap/576c63ebf3b84dfec8744ba0f021234213bf0dab/config/hocap_recordings.yaml'
def configure():
 p=ROOT/'archive_urls.yaml'
 if not p.exists():
  resp=requests.get(LABEL_SOURCE,timeout=15);resp.raise_for_status();p.write_bytes(resp.content)
 urls=yaml.safe_load(p.read_bytes())
 rr.ids.update({k:Path(val).stem for k,val in urls.items()})
def index_file(key):
 p=rr.out/f'{key}_index.json'
 if not p.exists():rr.index(key)
 return p
def get(key,names):
 names=list(names)
 wanted=set(names);rows={r[0]:r for r in json.loads(index_file(key).read_bytes()) if r[0] in wanted}
 if len(rows)!=len(wanted):raise KeyError(str(wanted-set(rows)))
 needed=[]
 for name in names:
  p=DATA/name
  if p.exists():
   data=p.read_bytes()
   if len(data)!=rows[name][1] or zlib.crc32(data)!=rows[name][4]:raise ValueError(name)
  else:needed.append(rows[name])
 if not needed:return [DATA/n for n in names]
 needed.sort(key=lambda r:r[3]);remote=rr.RangeFile(key);i=0
 while i<len(needed):
  j=i+1;off=needed[i][3]
  # Also avoid transferring large unrelated gaps in mixed archive folders.
  while j<len(needed) and needed[j][3]+needed[j][2]-off<4*1024*1024 and needed[j][3]-(needed[j-1][3]+needed[j-1][2])<8192:j+=1
  b=remote._read_range(off,min(remote.size,needed[j-1][3]+needed[j-1][2]+4096)-1)
  for name,size,csz,addr,crc,method in needed[i:j]:
   a=addr-off;n,m=struct.unpack_from('<HH',b,a+26);assert b[a:a+4]==b'PK\x03\x04' and b[a+30:a+30+n].decode()==name
   head=a+30+n+m; data=b[head:head+csz]
   if method==8:data=zlib.decompress(data,-15)
   if len(data)!=size or zlib.crc32(data)!=crc:raise ValueError('CRC mismatch: '+name)
   p=DATA/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(data)
  i=j
 return [DATA/n for n in names]
def candidates():
 proto=json.loads((ROOT/'selection_protocol.json').read_bytes())
 records=json.loads(CATALOG.read_bytes())['rows']
 out=[]
 for r in records:
  s,seq=r['sequence'].split('/')
  if s not in [f'subject_{j}' for j in proto['participants_in_order']] or 'RIGHT_HAND' not in r['classes'] or 'LEFT_HAND' in r['classes']: continue
  for o in r['classes']:
   if o in proto['eligible_packaging']:out.append((s,seq,o))
 return sorted(out,key=lambda t:(int(t[0].split('_')[1]),t[2] in ('G05_3','G04_2','G10_3','G16_4'),t[1],t[2]))
if __name__=='__main__':
 configure()
 rows=candidates()
 def meta(sub):
  names=sorted({s+'/'+seq+'/meta.yaml' for s,seq,o in rows if s==sub})
  if not names:return []
  return [(p.parent.as_posix().split('/')[-2:],yaml.safe_load(p.read_text())['task_id']) for p in get(sub,names)]
 with concurrent.futures.ThreadPoolExecutor(3) as pool:
  for res in pool.map(meta,sorted({s for s,_,_ in rows})):print(res,flush=True)
