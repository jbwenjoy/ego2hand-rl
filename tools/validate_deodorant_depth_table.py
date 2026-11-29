"""Paired no-hand checks in six source-detached windows, plus the original tipping trace."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
from compare_deodorant_depth_table import RUNS, estimate, depth_scene, passive

OUTPUT = RUNS / "deodorant_table_validation_v1"
COHORT = RUNS / "sdk_shared_cohort_table_v2"


def main():
    wp.set_device("cpu")
    for folder in sorted(COHORT.glob("*/*"),key=lambda p:p.name):
        if not (folder/"source.json").exists():
            continue
        source = json.loads((folder/"source.json").read_bytes())
        if source["object_id"] != "G19_3":
            continue
        output = OUTPUT / folder.name
        output.mkdir(exist_ok=True, parents=True)
        first, last = source["frames"]
        plane, fits = estimate(source["sequence"], [first,(first+last)//2,last])
        parquet, = folder.rglob("data.parquet")
        variant = depth_scene(parquet, plane, output/"flash")
        old = json.loads(parquet.with_name("export.json").read_bytes())["physics"]["table"]["z_intercept_m"]
        ref = np.load(parquet.with_name("reference_inputs.npz"))
        pos = ref["object_body_position"][:,0]
        quat = ref["object_body_wxyz"][:,0,[1,2,3,0]]
        d = ref["tip_to_scan_m"].reshape(len(pos),-1).min(1)
        result = dict(sequence=source["sequence"], role=folder.parent.name, coeff=plane.tolist(), fits=fits, windows={})
        for name,i in (("before",0),("after",len(pos)-7)):
            sl = slice(i,i+7)
            dist = np.linalg.norm(pos[sl]-pos[i],axis=1)*1000
            r = Rotation.from_quat(quat[sl])
            ang = np.rad2deg((r[0].inv()*r).magnitude())
            detached = d[sl].min()*1000
            assert detached>=30 and dist.max()<=5 and ang.max()<=5
            pose = np.r_[pos[i],quat[i]]
            row = dict(frames=ref["frames"][sl][[0,-1]].tolist(),min_tip_distance_mm=detached,source_peak_mm=dist.max(),source_peak_deg=ang.max())
            for mode, path, coef, align in (("baseline",parquet,np.array([0.,0.,old]),False),("depth",variant,plane,False),
                                            ("depth_touch",variant,plane,True)):
                sim=passive(path,coef,6,pose=pose,align=align)
                sim["stationary"]=sim["peak_rotation_deg"]<=5 and sim["peak_drift_mm"]<=5
                row[mode]=sim
            result["windows"][name]=row
        if folder.name=="subject_1_20231025_170959":
            trace=[]
            result["original_replay"]=passive(variant,plane,10,align=True,trace=trace)
            (output/"pivot.json").write_text(json.dumps(trace))
        (output/"results.json").write_text(json.dumps(result,indent=2))
        print(source["sequence"], "complete",flush=True)


if __name__=="__main__":
    main()

