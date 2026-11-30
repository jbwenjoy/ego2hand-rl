"""Isaac Sim PhysX evaluation of the standalone hand and passive cube."""

from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import torch

from ego2hand_rl.assets.robots import wuji_hand2
from ego2hand_rl.assets.scenes.reorient import mount_pose
from ego2hand_rl.envs.integrity import PhysicsStepError


@contextmanager
def isaac_session(experience: Path):
    try:
        from isaacsim import SimulationApp
    except ImportError as error:
        raise RuntimeError("Run Isaac evaluation with the Isaac Sim Python launcher") from error

    app = SimulationApp({"headless": True, "disable_viewport_updates": True, "hide_ui": True,
                         "fast_shutdown": False},
                        experience=str(experience.resolve(strict=True)))
    try:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("isaacsim.asset.importer.mjcf")
        app.update()
        yield
    finally:
        app.close(wait_for_replicator=False)


def _drive_parameters(hand, names):
    tree = ElementTree.parse(hand.path)
    if tree.find("compiler").get("angle") != "radian":
        raise ValueError("Expected radian joint ranges in the standalone hand MJCF")
    joints = {joint.get("name"): joint for joint in tree.findall("worldbody//joint")}
    drives = {drive.get("joint"): drive for drive in tree.findall("actuator/position")}
    if set(names) != set(drives) or not set(names) <= joints.keys():
        raise ValueError("Expected one MJCF position drive per policy joint")
    joint_ranges = np.array([joints[name].get("range").split() for name in names], dtype=np.float32)
    ctrl_ranges = np.array([drives[name].get("ctrlrange").split() for name in names], dtype=np.float32)
    actuator_forces = np.array([drives[name].get("forcerange").split() for name in names], dtype=np.float32)
    joint_forces = np.array([joints[name].get("actuatorfrcrange").split() for name in names], dtype=np.float32)
    gains = np.array([[drives[name].get("kp"), drives[name].get("kv", "0")] for name in names], dtype=np.float32)
    limits = np.maximum(joint_ranges[:, 0], ctrl_ranges[:, 0]), np.minimum(joint_ranges[:, 1], ctrl_ranges[:, 1])
    effort = np.minimum(np.abs(actuator_forces).min(axis=1), np.abs(joint_forces).min(axis=1))
    wrist = tree.find(f"worldbody/body[@name='{wuji_hand2.MOUNT}']/body[@name='{wuji_hand2.PALM}']")
    if wrist is None:
        raise ValueError("The standalone MJCF must place the wrist directly under the mount")
    position = np.fromstring(wrist.get("pos", "0 0 0"), sep=" ")
    orientation = np.fromstring(wrist.get("quat", "1 0 0 0"), sep=" ")
    return limits, gains, effort, mount_pose(hand, position, orientation)


def _placed_mjcf(hand, mount, directory: Path) -> Path:
    tree = ElementTree.parse(hand.path)
    compiler = tree.find("compiler")
    mesh_dir = hand.path.parent / compiler.get("meshdir", ".")
    compiler.set("meshdir", "meshes")
    (directory / "meshes").mkdir()
    for index, mesh in enumerate(tree.findall("asset/mesh")):
        path = (mesh_dir / mesh.get("file")).resolve(strict=True)
        filename = f"{index}_{path.name}"
        copyfile(path, directory / "meshes" / filename)
        mesh.set("file", filename)
    body = tree.find(f"worldbody/body[@name='{wuji_hand2.MOUNT}']")
    body.set("pos", " ".join(str(x) for x in mount[0]))
    body.set("quat", " ".join(str(x) for x in mount[1]))
    path = directory / "wuji_hand2.xml"
    tree.write(path, encoding="utf-8")
    return path


class IsaacHandPhysics:
    def __init__(self, scene, worlds: int, device: str):
        if worlds != 1 or device != "cpu" or scene.hand is None:
            raise ValueError("Isaac evaluation supports one CPU world with the standalone Wuji Hand 2 scene")
        import omni.kit.commands
        import omni.usd
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.version import get_version
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

        self.scene = scene
        self.up = torch.tensor([0., 0., 1.])
        self.limits, gains, effort, mount = _drive_parameters(scene.hand, scene.joints)
        if np.any(np.asarray(scene.home) < self.limits[0]) or np.any(np.asarray(scene.home) > self.limits[1]):
            raise ValueError("The home pose must lie within the drive and joint limits")
        self.sim = SimulationContext(physics_dt=scene.timestep, rendering_dt=scene.control_dt,
                                     stage_units_in_meters=1.0, backend="numpy", device="cpu")
        physics = self.sim.get_physics_context()
        physics.set_gravity(-9.81)
        physics.enable_gpu_dynamics(False)
        physics.set_broadphase_type("MBP")
        physics.set_solver_type("TGS")
        stage = omni.usd.get_context().get_stage()
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        ok, config = omni.kit.commands.execute("MJCFCreateImportConfig")
        if not ok:
            raise RuntimeError("Could not initialize the Isaac Sim MJCF importer")
        config.set_fix_base(True)
        config.set_import_inertia_tensor(True)
        config.set_self_collision(True)
        with TemporaryDirectory(prefix="ego2hand-isaac-") as work:
            asset = _placed_mjcf(scene.hand, mount, Path(work))
            ok, _ = omni.kit.commands.execute(
                "MJCFCreateAsset", mjcf_path=asset.as_posix(), import_config=config, prim_path="/World/Wuji",
            )
        roots = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
                 and prim.GetName() == wuji_hand2.MOUNT]
        if not ok or len(roots) != 1:
            raise RuntimeError("The Isaac importer did not create a unique fixed-base hand articulation")
        root_joint = UsdPhysics.FixedJoint.Get(stage, "/World/Wuji/joints/rootJoint_r_mount")
        if not root_joint or root_joint.GetBody0Rel().GetTargets() or len(root_joint.GetBody1Rel().GetTargets()) != 1:
            raise RuntimeError("Expected the imported mount to be anchored directly to the PhysX world")
        base = stage.GetPrimAtPath(root_joint.GetBody1Rel().GetTargets()[0])
        transform = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        # The importer puts the fixed constraint at the world origin even when the mount is posed.
        anchor = transform.Transform(Gf.Vec3d(*root_joint.GetLocalPos1Attr().Get()))
        local = root_joint.GetLocalRot1Attr().Get()
        orientation = transform.ExtractRotationQuat() * Gf.Quatd(local.GetReal(), Gf.Vec3d(*local.GetImaginary()))
        root_joint.GetLocalPos0Attr().Set(Gf.Vec3f(*anchor))
        root_joint.GetLocalRot0Attr().Set(Gf.Quatf(float(orientation.GetReal()), Gf.Vec3f(*orientation.GetImaginary())))
        collider_count = sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in stage.Traverse())
        if collider_count == 0:
            raise RuntimeError("The imported hand contains no collision shapes")

        body = UsdGeom.Cube.Define(stage, "/World/Object")
        body.CreateSizeAttr(2.0)
        body.AddScaleOp().Set(Gf.Vec3d(*map(float, scene.hand.cube.half_size)))
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(scene.hand.cube.mass)
        material = UsdShade.Material.Define(stage, "/World/ObjectMaterial")
        friction = float(scene.hand.cube.friction[0])
        surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        surface.CreateStaticFrictionAttr(friction)
        surface.CreateDynamicFrictionAttr(friction)
        UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(material, materialPurpose="physics")

        self.robot = Articulation(prim_paths_expr=str(roots[0].GetPath()))
        self.cube = RigidPrim(prim_paths_expr=str(body.GetPath()))
        palms = [prim for prim in stage.Traverse() if prim.GetName() == scene.palm
                 and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(palms) != 1:
            raise RuntimeError("The imported PhysX hand does not expose a unique palm rigid body")
        palm = RigidPrim(prim_paths_expr=str(palms[0].GetPath()), track_contact_forces=False)
        self.sim.play()
        self.sim.initialize_physics()
        self.robot.initialize()
        self.cube.initialize()
        palm.initialize()
        measured_pos, measured_quat = palm.get_world_poses(usd=False)
        expected_pose = scene.hand
        if (not np.allclose(measured_pos[0], expected_pose.palm_position, atol=2e-5, rtol=0)
                or not np.isclose(abs(np.dot(measured_quat[0], expected_pose.palm_orientation)), 1.0, atol=2e-5)):
            raise RuntimeError(f"PhysX placed the palm at {measured_pos[0]}, {measured_quat[0]}")
        if set(self.robot.dof_names) != set(scene.joints):
            raise RuntimeError("The imported PhysX articulation has different joint names")
        self.indices = np.array([self.robot.dof_names.index(name) for name in scene.joints])
        self.robot.set_gains(gains[None, :, 0], gains[None, :, 1], joint_indices=self.indices)
        self.robot.set_max_efforts(effort[None, :], joint_indices=self.indices)
        self.report = dict(
            engine="isaac", solver="PhysX/TGS", isaac_sim=list(get_version()), gpu_dynamics=False,
            timestep_s=scene.timestep, gravity=[0.0, 0.0, -9.81], articulation_joints=len(self.indices),
            hand_colliders=collider_count, asset_variant="isaac_mjcf_import_with_usd_cube", object_friction=friction,
        )
        self.position = np.array([scene.object_position], dtype=np.float32)
        self.orientation = np.array([scene.object_orientation], dtype=np.float32)

    def reset(self, ids, targets) -> None:
        if len(ids):
            q = targets.numpy()
            self.robot.set_joint_positions(q, joint_indices=self.indices)
            self.robot.set_joint_velocities(np.zeros_like(q), joint_indices=self.indices)
            self.robot.set_joint_position_targets(q, joint_indices=self.indices)
            self.cube.set_world_poses(self.position, self.orientation, usd=False)
            self.cube.set_velocities(np.zeros((1, 6), dtype=np.float32))

    def advance(self, targets) -> None:
        self.robot.set_joint_position_targets(targets.numpy(), joint_indices=self.indices)
        start = self.sim.current_time
        for _ in range(self.scene.substeps):
            self.sim.step(render=False)
        elapsed = self.sim.current_time - start
        if not np.isclose(elapsed, self.scene.control_dt, atol=1e-5, rtol=0):
            raise PhysicsStepError(f"Isaac PhysX advanced {elapsed:.6f} s for a {self.scene.control_dt:.6f} s command")

    def joint_state(self):
        q = self.robot.get_joint_positions(joint_indices=self.indices)
        v = self.robot.get_joint_velocities(joint_indices=self.indices)
        return torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(v, dtype=torch.float32)

    def object_pose(self):
        pos, quat = self.cube.get_world_poses(usd=False)
        return torch.as_tensor(np.concatenate((pos, quat), axis=-1), dtype=torch.float32)
