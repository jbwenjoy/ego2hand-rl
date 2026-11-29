"""Replay the recorded whiteboard actuator bus with one or two physics steps per command."""
from dataclasses import replace
from pathlib import Path
import json,hashlib
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation as R
from omegaconf import OmegaConf
from eval_multiskill_relation_pilot import FaceRecorder,rebuilt,WarpRLEnv,instantiate_typed,TrainingConfig,checkpoint_config,read_checkpoint_metadata,source_truth
from supermimic_research.ego.contact_relations import tangent_path_metrics
from supermimic_research.runtime.flash_quality import COMMANDS,STATES,play_recorded_controls
from supermimic_research.strict_json import write_json

OUT=Path("runs/contact_timestep_closeout_v1")
SRC=Path("runs/multiskill_oakink_wipe_adaptation_compact_v1/cold_279040_a1")
read=lambda p:json.loads(p.read_bytes())


def _work_reference(parquet, truth):
    with np.load(parquet.with_name("source_relations.npz")) as source:
        origin = source["support_origin"]
        basis = source["surface_basis"]
        intended = source["intended_work_intervals"]
        xy = source["features"][:, 5, 3:5]
        point = truth[0, :3, :3].T @ (origin + basis @ source["features"][0, 5, 3:6] - truth[0, :3, 3])
    return origin, basis, intended, xy, point


def run(factor, *, expect_exact=True, contact_capacity=None):
    report=read(SRC/"result.json")
    actor=Path(report["actor"]["path"]);pq=Path(report["reference"]["path"])
    for path,key in [(actor,"actor"),(pq,"reference")]:assert hashlib.sha256(path.read_bytes()).hexdigest()==report[key]["sha256"]
    truth,human,frames=source_truth(pq)
    meta=read_checkpoint_metadata(actor);cfg=checkpoint_config(meta)
    tc=instantiate_typed(OmegaConf.create(cfg["training"]),TrainingConfig)
    overrides = {"contact_capacity": contact_capacity} if contact_capacity is not None else {}
    env=rebuilt(pq,actor,True,**overrides);WarpRLEnv(env).set_curriculum(replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.));env.reset(frame_id=0)
    assert not env.config.auto_reset and not env.config.voc.max_force and not env.config.voc.max_torque
    origin,basis,intended,_,point = _work_reference(pq,truth)
    rec=FaceRecorder(env,point,env.config.observation.work_face_radius_m)
    with np.load(SRC/"trace.npz") as saved: orig={k:saved[k] for k in [*STATES,*["command_"+k for k in COMMANDS],"brush_face_normal_load_N","substep_contacts"]}
    if expect_exact:
        for k in STATES:np.testing.assert_array_equal(getattr(env.state_0,k).numpy(),orig[k][0])
    sub=env.config.sim.substeps;n=len(orig["joint_q"])-1;dt=env.sim_dt/factor
    assert n==126 and sub==40 and np.isclose(dt*factor*sub,1/30)
    tr, events = play_recorded_controls(env, rec, orig, subdivision=factor, stop_at_termination=False)
    stops = [dict(interval=event["interval"], causes=event["causes"]) for event in events if event["causes"]]
    sub*=factor
    loads=np.mean(tr["substep_contacts"].reshape(n,sub,6),axis=1)
    work=np.mean(np.array(rec.work_load).reshape(n,sub),axis=1);obj=tr["body_q"][:,rec.obj_id]
    if factor==1 and expect_exact:
        for k in STATES:np.testing.assert_array_equal(tr[k],orig[k])
        np.testing.assert_array_equal(tr["substep_contacts"],orig["substep_contacts"])
        np.testing.assert_array_equal(work,orig["brush_face_normal_load_N"])
    mass=report["contact_binding"]["mass_kg"];bw=mass*9.81
    rows=tr["contact_rows"];a,b=rows[:,:2].T;obj0=np.isin(a,rec.object_ids);obj1=np.isin(b,rec.object_ids)
    hand=(obj0&np.isin(b,rec.hand_ids))|(obj1&np.isin(a,rec.hand_ids))
    ticks=np.repeat(np.arange(n*sub),np.diff(tr["contact_offsets"]))//sub
    up=np.bincount(ticks[hand],weights=rows[hand,8]*np.where(obj0[hand],1.,-1.),minlength=n)/(sub*bw)
    yes=(up>=.1)&(loads[:,1]<.05*bw)
    poserr=np.linalg.norm(obj[:,:3]-truth[:n+1,:3,3],axis=1)*1000
    roterr=np.rad2deg((R.from_quat(obj[:,3:]).inv()*R.from_matrix(truth[:n+1,:3,:3])).magnitude())
    pts=R.from_quat(obj[:,3:]).apply(point)+obj[:,:3]
    mesh=env.solver.mj_model
    physical=dict(dt=dt,frames=frames[:n+1].tolist(),stops=stops[:1],original_steps=n*40,simulated_steps=n*sub,
        config_termination=cfg["env"]["termination"],supported=int(yes.sum()),longest_support=max((len(g) for g in np.split(np.flatnonzero(yes),np.where(np.diff(np.flatnonzero(yes))>1)[0]+1)),default=0),
        work_face_loaded_frames=np.flatnonzero(work>=.1*bw).tolist(),first_intended_interval=int(np.flatnonzero(intended)[0]),eligible_work=int(intended.sum()),
        loaded_work=int(np.sum(intended[:n]&(loads[:,0]>=.1*bw)&(work>=.1*bw))),
        peak_lift_mm=float(np.max(obj[:,2]-obj[0,2])*1000),source_lift_at_end_mm=float((truth[n,2,3]-truth[0,2,3])*1000),
        final_position_error_mm=float(poserr[-1]),final_orientation_error_deg=float(roterr[-1]),rms_position_mm=float(np.sqrt(np.mean(poserr**2))),
        peak_work_face_bw=float(work.max()/bw),object_pen_mm=float(tr["substep_contacts"][:,3].max()*1000),self_pen_mm=float(tr["substep_contacts"][:,4].max()*1000),
        final_xyz_error_mm=((obj[-1,:3]-truth[n,:3,3])*1000).tolist())
    np.savez_compressed(OUT/f"wipe_{factor}.npz",obj=obj,work_face_bw=work/bw,hand_up_bw=up,hand_normal_bw=loads[:,0]/bw,support_bw=loads[:,1]/bw,
        work_point_world=pts,source_pose=truth[:n+1],poserr=poserr,roterr=roterr)
    (OUT/f"wipe_{factor}.json").write_text(json.dumps(physical,indent=2))
    print(factor,{k:v for k,v in physical.items() if k not in ("frames","config_termination")},flush=True)

def corrected_inputs(legacy_root=Path(".")):
    fixture = read(Path(__file__).resolve().parents[1] / "configs/whiteboard_corrected_fixture.json")
    paths = {}
    for label, item in fixture.items():
        path = legacy_root / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Frozen corrected whiteboard input changed: {path}")
        paths[label] = path
    receipt = read(legacy_root / SRC / "result.json")
    actor, parquet = [Path(receipt[key]["path"]) for key in ("actor", "reference")]
    for path, key in ((actor, "actor"), (parquet, "reference")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt[key]["sha256"]:
            raise ValueError(f"Frozen whiteboard {key} changed")
    return paths, actor, parquet


def run_corrected(*, expect_exact=True, contact_capacity=None, contact_cone=None, recorder_factory=FaceRecorder):
    """Evaluate the archived phase-2 corrected command prefix and its reversal."""
    paths, actor, parquet = corrected_inputs()
    truth, _, frames = source_truth(parquet)
    overrides = {"contact_capacity": contact_capacity} if contact_capacity is not None else {}
    env = rebuilt(parquet, actor, True, contact_cone=contact_cone, **overrides)
    env.reset(frame_id=0)
    origin, basis, intended, reference_xy, point = _work_reference(parquet, truth)
    with np.load(paths["commands"]) as source:
        tape = {key: source[key] for key in source.files}
    rec = recorder_factory(env, point, env.config.observation.work_face_radius_m)
    trace, events = play_recorded_controls(env, rec, tape, stop_at_termination=False)
    obj = trace["body_q"][:, rec.obj_id]
    n = len(obj) - 1
    substeps = env.config.sim.substeps
    body_weight = env.model.body_mass.numpy()[rec.obj_id] * 9.81
    hand = trace["substep_contacts"].reshape(n, substeps, 6).mean(1)[:, 0] / body_weight
    work = np.asarray(rec.work_load).reshape(n, substeps).mean(1) / body_weight
    world_point = R.from_quat(obj[:, 3:]).apply(point) + obj[:, :3]
    xy = ((world_point - origin) @ basis)[:, :2]
    source_xy = reference_xy[:n + 1]
    loaded = intended[:n] & (work >= .1) & (hand >= .1)
    first = next((event for event in events if event["terminated"] or event["truncated"]), None)
    prefix = first["interval"] if first is not None else n
    by_stroke = []
    for planned in read(paths["segments"])["segments"][:2]:
        start, end = planned["intervals"]
        segment = slice(start, end + 1)
        points = slice(start, end + 2)
        stats = tangent_path_metrics(source_xy[points], xy[points], np.ones(end - start + 1, dtype=bool))
        by_stroke.append(dict(intervals=[start, end], **stats, all_dual_loaded=bool(loaded[segment].all())))
        if expect_exact:
            np.testing.assert_allclose(stats["directional_progress"], planned["progress"], rtol=0, atol=1e-6)
    if expect_exact:
        np.testing.assert_array_equal(trace["body_q"], tape["body_q"])
        with np.load(paths["signals"]) as expected:
            for label, values in (("obj", obj), ("work", work), ("hand", hand), ("loaded", loaded), ("xy", xy)):
                np.testing.assert_array_equal(values, expected[label], err_msg=f"Corrected replay signal {label}")
        expected = read(paths["metrics"])
        assert int(loaded.sum()) == expected["dual_loaded"] and prefix == expected["n"]
    report = dict(
        control_intervals=n, reference_intervals=len(frames) - 1, initial_timestep_s=env.sim_dt,
        first_terminal_event=first, dual_loaded=int(loaded.sum()),
        dual_loaded_before_terminal=int(loaded[:prefix].sum()), source_work_intervals=int(intended.sum()),
        forward=by_stroke[0], reversal=by_stroke[1], completed_source_clip=prefix == len(frames) - 1,
    )
    if contact_cone is not None:
        report["contact_cone"] = contact_cone
    write_json(OUT / "wipe_corrected.json", report)
    np.savez_compressed(OUT / "wipe_corrected.npz", obj=obj, hand=hand, work=work,
                        loaded=loaded, xy=xy, source_xy=source_xy)
    print(report, flush=True)
    return report


if __name__=="__main__":
    wp.set_device("cpu")
    for factor in (1,2):run(factor)
