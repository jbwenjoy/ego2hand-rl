"""Previous control interval's signed actuator torque, in named Wuji finger order."""
from dataclasses import dataclass, replace

import numpy as np
import warp as wp
from flash_chord.envs.observation import PolicyObservationConfig


@wp.kernel
def _accumulate(actuation: wp.array2d(dtype=wp.float32), dofs: wp.array(dtype=wp.int32),
                total: wp.array2d(dtype=wp.float32)):
    world, joint = wp.tid()
    total[world,joint] += actuation[world,dofs[joint]]


@wp.kernel
def _compose(base: wp.array(dtype=wp.float32), width: int, total: wp.array2d(dtype=wp.float32),
             scale: wp.array(dtype=wp.float32), episode: wp.array(dtype=wp.int32),
             output: wp.array(dtype=wp.float32)):
    world, column = wp.tid()
    value = float(0.0)
    if column < width:
        value = base[world*width+column]
    elif episode[world] != 0:
        joint = column-width
        value = total[world,joint]*scale[joint]
    output[world*(width+20)+column] = value


@dataclass(frozen=True)
class TorqueObservationConfig(PolicyObservationConfig):
    def build(self, scene, action, command, contact, timestep, episode_step, reference_joint_q_offset, device=None):
        spec = self
        if not self.contact_position.enabled and not self.contact_direction.enabled:
            # FlashCHORD indexes one set of live-contact slots per configured side.
            spec = replace(self,contact_sides=())
        native = PolicyObservationConfig.build(spec,scene,action,command,contact,timestep,episode_step,
                                              reference_joint_q_offset,device)
        return FingerTorqueObservation(native, episode_step)


class FingerTorqueObservation:
    def __init__(self, native, episode):
        self.native = native
        self.episode = episode
        self.worlds = episode.shape[0]
        self.observation_dim = native.observation_dim+20
        self.block_names = (*native.block_names,"right_finger_mean_actuator_torque_normalized")
        self.block_ranges = (*native.block_ranges,(native.observation_dim,self.observation_dim))
        self.observation = wp.zeros(self.worlds*self.observation_dim,dtype=wp.float32,device=episode.device)
        self.total = wp.zeros((self.worlds,20),dtype=wp.float32,device=episode.device)
        self.scale = None

    def compute(self,state):
        return self.compute_into(state,self.observation)

    def compute_into(self,state,output):
        if self.scale is None:
            raise RuntimeError("Bind finger torque acquisition before resetting or stepping the environment")
        base=self.native.compute(state)
        wp.launch(_compose,dim=(self.worlds,self.observation_dim),device=self.episode.device,
                  inputs=[base,self.native.observation_dim,self.total,self.scale,self.episode],outputs=[output])
        return output

    def bind(self,env):
        if self.scale is not None:
            raise RuntimeError("Finger torque acquisition already bound")
        hand=env.scene.layout.hand("right")
        model=env.solver.mj_model
        dofs=[]
        for name in hand.finger_joint_names:
            matches=[i for i in range(model.njnt) if model.joint(i).name.rsplit("/",1)[-1].endswith(name)]
            if len(matches)!=1:
                raise ValueError(f"Cannot uniquely locate torque source for {name}")
            dofs.append(model.jnt_dofadr[matches[0]])
        limits=env.model.joint_effort_limit.numpy()[list(hand.finger_dof_ids)]
        if limits.shape!=(20,) or not np.isfinite(limits).all() or np.any(limits<=0):
            raise ValueError("Expected twenty finite positive finger effort limits")
        indices=wp.array(dofs,dtype=wp.int32,device=env.device)
        self.scale=wp.array(1/(limits*env.config.sim.substeps),dtype=wp.float32,device=env.device)
        solve=env.solver.step
        transition=env._transition

        def sample(*args,**kwargs):
            solve(*args,**kwargs)
            wp.launch(_accumulate,dim=(self.worlds,20),device=env.device,
                      inputs=[env.solver.mjw_data.qfrc_actuator,indices],outputs=[self.total])

        def begin_interval():
            self.total.zero_()
            transition()

        env.solver.step=sample
        env._transition=begin_interval


def bind_torque_observation(env):
    if isinstance(env.observation_strategy,FingerTorqueObservation):
        env.observation_strategy.bind(env)
