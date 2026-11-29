"""Screen with the frozen training collision graph, then score the matched passive reset."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh
import warp as wp

from compare_deodorant_depth_table import passive
from match_cards_backends import compile_table, native, summarize
from probe_flash_wuji_replay import rebuilt
from screen_scan_coverage import RADII, N_DIRECTIONS, rollout
from select_scan_minimax import model_for, sample, sha, write
from stage_scan_blind import ROOT, DATA
from supermimic_research.runtime.compiled_support_geometry import object_support_parts, mesh_support_vertices

OUT = Path("runs/compiled_ring_recheck_v1")


def read(path):
    return json.loads(path.read_bytes())


def prepare(case):
    oid = case["object"]
    original = read(ROOT / (oid + "_prediction.json"))
    folder = OUT / oid
    folder.mkdir(parents=True, exist_ok=True)
    parquet, = (ROOT/oid/"flash").rglob("data.parquet")
    for name, digest in original["files"].items():
        assert sha(next((ROOT/oid/"flash").rglob(name))) == digest
    env = rebuilt(parquet, Path("runs/sdk_shared_recovery_v1/train/checkpoints/policy_1255680.safetensors"),
                  True, sim_profile="supermimic_research.runtime.phase2_contact.Hand12Carton6Config")
    parts = object_support_parts(env)
    assert len(parts) == len(original["files"])
    paths = []
    for i, pts in enumerate(parts):
        p = folder/f"part_{i}.obj"
        trimesh.convex.convex_hull(pts).export(p, digits=12)
        paths.append(p)
    cloud = np.concatenate(parts)
    hull = trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull
    model = model_for(paths,hull)
    errors = []
    for i, points in enumerate(parts):
        native_pts = mesh_support_vertices(model,i+1)
        error = max(cKDTree(points).query(native_pts)[0].max(), cKDTree(native_pts).query(points)[0].max())
        errors.append(float(error*1000))
        assert error < 1e-6
    directions, values = [], []
    for base in sample(hull,hull.center_mass)[::5]:
        offsets = [[0.,0.,0.]]
        for radius in RADII:
            for a in np.arange(N_DIRECTIONS)*2*np.pi/N_DIRECTIONS:
                offsets.append([radius*np.cos(a),radius*np.sin(a),0.])
        for off in offsets:
            rot = Rotation.from_rotvec(np.deg2rad(off))*base
            directions.append(rot.inv().apply([0,0,-1]))
            values.append(rollout(model,rot,cloud)[:2])
    coef = np.array(original["coeff"]); n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n)
    predictions = {}
    for phase, window in case["windows"].items():
        pose=np.array(window["pose"]);r=Rotation.from_quat(pose[3:])
        dots = np.array(directions)@r.inv().apply(-n)
        idx=int(np.argmax(dots)); mm,deg=values[idx]
        dz=-((r.apply(cloud)+pose[:3]-[0,0,coef[2]])@n).min()/n[2]
        predictions[phase]=dict(mm=mm,deg=deg,stable=max(mm,deg)<=5,reset_dz_mm=dz*1000)
    report=dict(files={p.name:sha(p) for p in paths},vertices=[len(x) for x in parts],max_graph_error_mm=max(errors),
                samples=len(values),windows=predictions)
    write(folder/"prediction.json",report)


def run(case,digest):
    oid=case["object"];folder=OUT/oid;pf=folder/"prediction.json";assert sha(pf)==digest
    pred=read(pf); old=read(ROOT/oid/"replay.json")
    pq,=(ROOT/oid/"flash").rglob("data.parquet")
    original=read(ROOT/(oid+"_prediction.json"));coef=np.array(original["coeff"])
    hull=trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull
    paths=[]
    for name,checksum in pred["files"].items():
        assert sha(folder/name)==checksum
        paths.append(folder/name)
    native_model=compile_table(paths,hull,coef)
    result={}
    for phase, window in case["windows"].items():
        pose=np.array(window["pose"]);guess=pred["windows"][phase]
        sim=passive(pq,coef,6,pose=pose,align=True,verify_support="box",compiled_support=True)
        assert abs(sim["initial_signed_gap_mm"])<.001
        assert abs(sim["reset_dz_mm"]-guess["reset_dz_mm"])<.001
        for field in ("friction","solref","solimp","mass","inertia","dt","object_collision_count"):
            np.testing.assert_allclose(sim["fixture"][field],old[phase]["sim"]["fixture"][field])
        pose[2]+=sim["reset_dz_mm"]/1000
        pose=pose.astype(np.float32).astype(float)
        metrics=summarize(native(native_model,pose,coef,240),pose)[0]
        result[phase]=dict(prediction=guess,actual=sim,stable=max(sim["peak_rotation_deg"],sim["peak_drift_mm"])<=5,
                           native_exact=metrics,change_in_reset_mm=sim["reset_dz_mm"]-old[phase]["sim"]["reset_dz_mm"])
    write(folder/"results.json",result)


def main():
    wp.set_device("cpu")
    cases=read(ROOT/"source_selection.json")["cases"]
    locks={}
    for c in cases:
        prepare(c);oid=c["object"];locks[oid]=sha(OUT/oid/"prediction.json")
    write(OUT/"predictions_lock.json",locks)
    for c in cases:run(c,locks[c["object"]])


if __name__=="__main__":main()
