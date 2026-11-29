from pathlib import Path
import zipfile,json
from taco_sample import RemoteZip
out=Path(__file__).resolve().parent
seq='(put out, spoon, plate)/20231024_068'
with zipfile.ZipFile(RemoteZip('Egocentric_Camera_Parameters.zip')) as z:
 for m,filename in [('egocentric_frame_extrinsic.npy','spoon_extrinsic.npy'),('egocentric_intrinsic.txt','spoon_intrinsics.txt')]:
  key=f'Egocentric_Camera_Parameters/{seq}/{m}'
  (out/filename).write_bytes(z.read(key))
