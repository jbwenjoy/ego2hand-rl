"""Verify recorded substep torque, terminal successors and selective resets on native CPU/CUDA."""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import warp as wp

from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from supermimic_research.runtime.flash_multiref import build_native_shard, GeometryObservationLayout
from supermimic_research.strict_json import write_json


def check(device,out):
    manifest=json.loads(Path("runs/s9_sdk_training_pair_v1/plan.json").read_bytes())
    parquet=Path(manifest["reference"]["path"])
    policy=Path(json.loads(Path("runs/s9_hand_stiffness_rollouts_v2/baseline/report.json").read_bytes())["policy"]["path"])
    wp.set_device(device)
    rows=[]
    for mode, width in (("contact",276),("contact_torque",296),("torque",170)):
        cfg=OmegaConf.create(checkpoint_config(read_checkpoint_metadata(policy)))
        cfg.env.sim._target_="supermimic_research.runtime.phase2_contact.Hand12Carton6Config"
        cfg.scene.world_count=2
        if mode!="contact":
            cfg.env.observation._target_="supermimic_research.runtime.flash_torque.TorqueObservationConfig"
        if mode=="torque":
            cfg.env.observation.contact_position.enabled=False
            cfg.env.observation.contact_direction.enabled=False
        native,_=build_native_shard(cfg,parquet,worlds=2,capture=False)
        env=native.env
        layout=GeometryObservationLayout.from_native(env.observation_strategy)
        assert layout.observation_dim==width and env.config.auto_reset
        if mode=="contact":
            rows.append(dict(mode=mode,width=width))
            continue
        names=env.scene.layout.hand("right").finger_joint_names
        model=env.solver.mj_model
        joints=[next(j for j in range(model.njnt) if model.joint(j).name.endswith(name)) for name in names]
        dofs=model.jnt_dofadr[joints]
        expected_limits=np.array([model.jnt_actfrcrange[j,1] for j in joints])
        assert np.all(expected_limits>0)
        # Store raw values from each distinct solver output during the same captured graph.
        raw=[wp.empty_like(env.solver.mjw_data.qfrc_actuator) for _ in range(40)]
        solve=env.solver.step
        count=0
        def record(*args,**kwargs):
            nonlocal count
            solve(*args,**kwargs)
            wp.copy(raw[count%40],env.solver.mjw_data.qfrc_actuator)
            count+=1
        env.solver.step=record
        if device.startswith("cuda"):
            env.capture_step()
        def channels(buffer):
            return buffer.numpy().reshape(2,-1)[:,-20:]
        env.reset(reset_frame=wp.array([env.reference.num_frames-2,0],dtype=wp.int32,device=device))
        assert np.all(channels(env.observation)==0)
        mixed=False
        error=0.
        for value in (.3,-.5,.7):
            commands=np.full((2,26),value,dtype="f4")
            commands[1]*=-1
            env.step(wp.array(commands.reshape(env.action_input.shape),dtype=wp.float32,device=device))
            sample=np.stack([r.numpy()[:,dofs] for r in raw])
            expected=sample.mean(axis=0,dtype=np.float64)/expected_limits
            terminal=channels(env.terminal_observation)
            np.testing.assert_allclose(terminal,expected,atol=2e-6,rtol=2e-5)
            error=max(error,float(np.max(np.abs(terminal-expected))))
            reset=env.episode_step.numpy()==0
            mixed |= bool(reset.any() and not reset.all())
            expected[reset]=0
            np.testing.assert_allclose(channels(env.observation),expected,atol=2e-6,rtol=2e-5)
        assert mixed and np.any(terminal>0) and np.any(terminal<0)
        old=channels(env.observation).copy()
        env.reset(frame_id=0,reset_mask=wp.array([0,1],dtype=wp.int32,device=device))
        np.testing.assert_array_equal(channels(env.observation)[0],old[0])
        np.testing.assert_array_equal(channels(env.observation)[1],0.)
        rows.append(dict(mode=mode,width=width,batch=2,mixed_auto_reset=mixed,maximum_absolute_error=error))
    write_json(out,dict(device=device,rows=rows))
    print(rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("device");p.add_argument("out",type=Path)
    args=p.parse_args()
    check(args.device,args.out)
