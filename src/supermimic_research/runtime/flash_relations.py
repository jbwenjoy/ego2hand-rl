"""Source-relation lookup at the simulator's clock, including pre-reset terminal observations."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import warp as wp
from .flash_torque import TorqueObservationConfig,bind_torque_observation
from supermimic_research.artifacts import file_pin
from supermimic_research.ego.contact_relations import FIELDS,SLOTS


def orient_exported_table(setup,parquet):
    manifest=Path(parquet).with_name("export.json")
    if not manifest.is_file():
        return
    physics=json.loads(manifest.read_bytes()).get("physics",{})
    if "support_shape_quat_xyzw" not in physics:
        return
    scene=setup.scene
    model=scene.model
    shape,=scene.support.shapes.ids()
    if model.shape_count%scene.world_count:
        raise ValueError("Expected replicated support geometry")
    ids=shape+np.arange(scene.world_count)*(model.shape_count//scene.world_count)
    xf=model.shape_transform.numpy()
    np.testing.assert_allclose(xf[ids,:3],np.broadcast_to(physics["support_shape_center_m"],(len(ids),3)),rtol=0,atol=1e-6)
    # FlashCHORD v0.4 reads support translation and size. Apply the exported
    # local orientation to the Newton shapes before MuJoCo-Warp compiles them.
    xf[ids,3:]=physics["support_shape_quat_xyzw"]
    model.shape_transform.assign(xf)


@wp.kernel
def _append_reference(base:wp.array(dtype=wp.float32),reference:wp.array2d(dtype=wp.float32),
                      clock:wp.array(dtype=wp.int32),width:int,extra:int,frames:int,
                      output:wp.array(dtype=wp.float32)):
    world,col=wp.tid()
    value=float(0.0)
    if col<width:
        value=base[world*width+col]
    else:
        frame=wp.clamp(clock[world],0,frames-1)
        value=reference[frame,col-width]
    output[world*(width+extra)+col]=value


@dataclass(frozen=True)
class RelationTorqueConfig(TorqueObservationConfig):
    use_relation_reward: bool = False
    work_face_radius_m: float = .025
    def build(self,scene,action,command,contact,timestep,episode_step,reference_joint_q_offset,device=None):
        torque=super().build(scene,action,command,contact,timestep,episode_step,reference_joint_q_offset,device)
        return RelationObservation(torque,timestep)


class RelationObservation:
    def __init__(self,torque,clock):
        self.torque=torque
        self.clock=clock
        self.extra=len(SLOTS)*len(FIELDS)
        self.observation_dim=torque.observation_dim+self.extra
        self.block_names=(*torque.block_names,*(f"source_relation_{s}" for s in SLOTS))
        self.block_ranges=(*torque.block_ranges,*[(torque.observation_dim+i*len(FIELDS),torque.observation_dim+(i+1)*len(FIELDS)) for i in range(len(SLOTS))])
        self.observation=wp.zeros(torque.worlds*self.observation_dim,dtype=wp.float32,device=clock.device)
        self.reference=None

    def compute(self,state):
        return self.compute_into(state,self.observation)

    def compute_into(self,state,output):
        if self.reference is None:raise RuntimeError("Unbound source relation reference")
        # Do not change the outer primary observation when publishing terminal values.
        base=self.torque.compute(state)
        wp.launch(_append_reference,dim=(self.torque.worlds,self.observation_dim),device=self.clock.device,
                  inputs=[base,self.reference,self.clock,self.torque.observation_dim,self.extra,self.reference.shape[0]],outputs=[output])
        return output


def bind_wuji_observation(env,parquet):
    obs=env.observation_strategy
    if not isinstance(obs,RelationObservation):
        bind_torque_observation(env)
        return
    path=Path(parquet).with_name("source_relations.npz")
    with np.load(path,allow_pickle=False) as saved:
        data=saved["features"]
        frames=saved["frames"]
        basis=saved["surface_basis"]
        origin=saved["support_origin"]
        assert list(saved["field_names"])==list(FIELDS) and list(saved["slot_names"])==list(SLOTS)
    with np.load(path.with_name("reference_inputs.npz")) as reference:
        np.testing.assert_array_equal(frames,reference["frames"])
        if data[0,-1,0]:
            from scipy.spatial.transform import Rotation
            world=origin+basis@data[0,-1,3:6]
            rotation=Rotation.from_quat(reference["object_body_wxyz"][0,0],scalar_first=True)
            point=rotation.inv().apply(world-reference["object_body_position"][0,0])
        else:
            point=np.zeros(3)
    if data.shape!=(env.reference.num_frames,len(SLOTS),len(FIELDS)) or not np.isfinite(data).all():
        raise ValueError("Relation reference must match the full, original motion clock")
    obs.torque.bind(env)
    physics=json.loads(path.with_name("export.json").read_bytes())["physics"]
    if "work_support_names" in physics:
        labels={env.model.shape_label[s].rsplit("/",1)[-1]:s for s in env.scene.support.shapes.ids()}
        if set(labels)!=set(physics["work_support_names"])|{"Table"}:
            raise ValueError("Loaded table and finite work surface differ from the export")
        env.wuji_work_support_ids=tuple(labels[name] for name in physics["work_support_names"])
        if "work_front_normal" in physics:
            normal=np.asarray(physics["work_front_normal"],float)
            if normal.shape!=(3,) or not np.isclose(np.linalg.norm(normal),1.,atol=1e-6):
                raise ValueError("Expected a unit world-space work-face normal")
            env.wuji_work_front_normal=normal
    obs.reference=wp.array(data.reshape(len(frames),obs.extra),dtype=wp.float32,device=env.device)
    env.solver.wuji_conditioning["source_relations_sha256"]=file_pin(path)["sha256"]
    if env.config.observation.use_relation_reward:
        from .flash_relation_reward import RelationObjective
        env.objective=RelationObjective(env,obs.reference,point,origin,basis,env.config.observation.work_face_radius_m)
