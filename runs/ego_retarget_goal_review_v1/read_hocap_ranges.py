from pathlib import Path
import concurrent.futures, io, json, re, zipfile
import requests
out = Path('runs/ego_retarget_goal_review_v1/hocap')
out.mkdir(exist_ok=True)
ids = {'poses':'2lofbp2yd005d8o213ns77mdrtxg8eep','models':'con44iqej33weg9f3rpxof61eh3x2x21','subject_1':'w0voy9bixtxyclo52841xyamock2lxpt','labels':'ayd4st2wo588z2yqbuxalptxnz2qxlj5','calibration':'nlp4c6vtd0n8o0entxlh1vxdpcdeh0h8'}
def get_url(key):
    return f'https://utdallas.box.com/shared/static/{ids[key]}.zip'
class RangeFile(io.RawIOBase):
    def __init__(self,key):
        self.key=key
        self.session=requests.Session()
        self.url=get_url(key)
        self.pos=0
        self.cache=(0,b'')
        self.size=None
        self._read_range(0,0)
    def _read_range(self,a,b):
        with self.session.get(self.url,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'},stream=True,timeout=(12,30)) as resp:
            cr=resp.headers.get('Content-Range','')
            m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',cr)
            if resp.status_code != 206 or not m or (int(m[1]),int(m[2]))!=(a,b):
                raise ValueError(f'{self.key}: bytes {a}-{b}, returned {resp.status_code} {cr}')
            self.url=resp.url
            self.size=int(m[3])
            data=resp.content
            if len(data)!=b-a+1: raise IOError('range truncated')
        return data
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,pos,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+pos
        if self.pos<0: raise IOError('negative offset')
        return self.pos
    def read(self,n=-1):
        start=self.pos
        end=self.size if n<0 else min(self.size,start+n)
        if start>=end: return b''
        off,data=self.cache
        if not (off<=start and end<=off+len(data)):
            off=start//65536*65536
            stop=min(self.size,max(end,off+65536))
            data=self._read_range(off,stop-1)
            self.cache=off,data
        self.pos=end
        return data[start-off:end-off]
def index(key):
    h=RangeFile(key)
    with zipfile.ZipFile(h) as z:
        rows=[(a.filename,a.file_size,a.compress_size,a.header_offset,a.CRC,a.compress_type) for a in z.infolist() if not a.is_dir()]
    (out/f'{key}_index.json').write_text(json.dumps(rows,separators=(',',':')),encoding='utf8')
    return (key,len(rows),rows[0][0],rows[-1][0])
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for r in pool.map(index,('poses','models','subject_1')): print(r,flush=True)
