"""Development direct-SDK baseline using a fixed tilted table and free rigid brush."""
from pathlib import Path
import json
import time
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.ego import hocap_carton_control as control
from supermimic_research.ego.wuji_sdk_retarget import apply_hand2_reference
from supermimic_research.strict_json import write_json


def main():
    start=time.monotonic()
    root=Path(__file__).resolve().parents[1]
    folder=root/"runs/multiskill_intake_v1/brush_development_full"
    out=root/"runs/multiskill_brush_direct_v1";out.mkdir(exist_ok=False)
    receipt=json.loads((folder/"development.json").read_bytes())
    source=json.loads(verify_file_pin(receipt["source"]).read_bytes())
    hull=trimesh.load_mesh(verify_file_pin(source["geometry"]["hull"]),process=False)
    with np.load(verify_file_pin(source["source_poses"])) as a:
        poses=a["world_from_carton"];hand=a["world_right_hand21"];frames=a["frames"]
    with np.load(verify_file_pin(receipt["angles"])) as a:
        angles=a["finger_q"];np.testing.assert_array_equal(a["frames"],frames)
    evidence=folder.parent/"brush_subject_4/source.npz"
    with np.load(evidence) as a:
        coeff=a["table_coeff"];point=a["brush_point_local"];work=a["frames"]
    normal=np.r_[-coeff[:2],1.];normal/=np.linalg.norm(normal)
    xyz=hull.vertices@poses[0,:3,:3].T+poses[0,:3,3]
    intercept=float((xyz[:,2]-xyz[:,:2]@coeff[:2]).min())
    model,wrist=control.create_scene(hand,poses[0],hull,.15,.7,normal,intercept,1/1200)
    table=model.geom("table").id;tool=model.geom("carton_collision").id
    ids=[i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]]
    for i in ids:
        model.geom_solref[i]=[.006,1.] if i in (table,tool) else [.012,1.5]
        model.geom_friction[i,0]=.7
    for i,(a,b) in enumerate(zip(model.pair_geom1,model.pair_geom2)):
        model.pair_solref[i]=[.006,1.] if {a,b}=={table,tool} else [.012,1.5]
        model.pair_friction[i,:2]=.7
    fingers,tips,clips=apply_hand2_reference(model,wrist,angles)
    mjb=out/"scene.mjb";mujoco.mj_saveModel(model,str(mjb),None)
    limits=dict(pos_gain=32.,rot_gain=35.,lin_damping=65.,ang_damping=1.1,vmax=1.8,wmax=8.,max_force=55.,max_torque=4.)
    tr=control.replay(model,wrist,fingers,np.arange(len(frames))/30,limits)
    error=control.audit_commands(mujoco.MjModel.from_binary_path(str(mjb)),tr)
    actual=tr["world_from_carton_sim"]
    q=frames.searchsorted(work)
    assert np.array_equal(frames[q],work)
    def path(p):
        v=np.diff(p[q,:3,:3]@point+p[q,:3,3],axis=0)
        return v-np.outer(v@normal,normal)
    target_delta,actual_delta=path(poses),path(actual)
    hand_load=tr["interval_hand_carton_normal_impulse_Ns"][q[1:]]*30/(.15*9.81)
    table_load=tr["interval_table_carton_normal_impulse_Ns"][q[1:]]*30/(.15*9.81)
    np.savez_compressed(out/"trace.npz",**tr,source_frames=frames,source_object=poses)
    write_json(out/"result.json",dict(source=file_pin(folder/"development.json"),brush_evidence=file_pin(evidence),
        native_backend=mujoco.__version__,native_dt=model.opt.timestep,substeps=int(tr["frame_end_substep"][-1]),
        assumed_mass_kg=.15,table_depth_intercept_m=float(coeff[2]),table_initial_aligned_intercept_m=intercept,
        clipped_finger_entries=clips,work_frames=[int(work[0]),int(work[-1])],
        reference_brush_path_mm=float(1000*np.linalg.norm(target_delta,axis=1).sum()),
        simulated_brush_path_mm=float(1000*np.linalg.norm(actual_delta,axis=1).sum()),
        signed_directional_progress=float((target_delta*actual_delta).sum()/np.square(target_delta).sum()),
        working_intervals=len(q)-1,hand_and_table_load_intervals=int(((hand_load>=.1)&(table_load>=.1)).sum()),
        object_position_rms_mm=float(1000*np.sqrt(np.square(actual[:,:3,3]-poses[:,:3,3]).sum(1).mean())),
        maximum_object_penetration_mm=float(1000*tr["interval_max_carton_penetration_m"].max()),
        initial_to_peak_height_mm=float(1000*(actual[:,2,3]-actual[0,2,3]).max()),
        reference_peak_height_mm=float(1000*(poses[:,2,3]-poses[0,2,3]).max()),
        independent_command_replay_max_error=error,wall_seconds=time.monotonic()-start,
        scope="Development diagnostic, single convex rigid brush proxy. Table load can act anywhere on the brush. No force labels in the human video."))


if __name__=="__main__":main()
