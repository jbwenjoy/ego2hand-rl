from pathlib import Path,PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import hashlib,urllib.request as u,json,urllib.parse as url,time
import xml.etree.ElementTree as ET
out=Path(__file__).resolve().parent
sha='34e5a838eaf4a1fa69d947c395bc8f44bc0cda56';repo='agibot-world/GenieSimAssets';prefix='mujoco/rubik_cube/'
api=f'https://huggingface.co/api/datasets/{repo}/tree/{sha}/{prefix.rstrip("/")}?recursive=true&limit=1000'
rows={x['path']:x for x in json.load(u.urlopen(api,timeout=20)) if x['type']=='file'}
def fetch(key):
    assert key.startswith(prefix) and '..' not in PurePosixPath(key).parts
    r=rows[key];dst=out/'official'/key[len(prefix):];dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.is_file():
        req=f'https://huggingface.co/datasets/{repo}/resolve/{sha}/'+url.quote(key)
        for i in range(3):
            try:
                with u.urlopen(req,timeout=35) as source:payload=source.read()
                if len(payload)!=r['size']:raise IOError('incomplete '+key)
                break
            except OSError:
                if i==2:raise
                time.sleep(1+i)
    else: payload=dst.read_bytes()
    assert len(payload)==r['size']
    h=hashlib.sha256(payload).hexdigest()
    if r.get('lfs'):assert h==r['lfs']['oid']
    else:assert hashlib.sha1((f'blob {len(payload)}\0').encode()+payload).hexdigest()==r['oid']
    if not dst.exists():
        temp=dst.with_suffix(dst.suffix+'.partial');temp.write_bytes(payload);temp.replace(dst)
    return dict(file=key[len(prefix):],bytes=len(payload),sha256=h)
scene=fetch(prefix+'scene.xml');m=ET.parse(out/'official/scene.xml');meshes={prefix+'assets/'+n.get('file') for n in m.findall('asset/mesh')}
assert len(meshes)==93 and not m.findall('.//include')
extra={prefix+n for n in ('README.md','MANIFEST.json','initial_state.json','initial_joints.json')}&rows.keys()
with ThreadPoolExecutor(6) as pool: assets=list(pool.map(fetch,sorted(meshes|extra)))
(out/'manifest.json').write_text(json.dumps(dict(repository=repo,revision=sha,source_subtree=prefix,scene=scene,files=assets),indent=2)+'\n')
print(len(meshes),sum(v['bytes'] for v in assets))

