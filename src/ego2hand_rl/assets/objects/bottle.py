"""Procedural passive bottle, detachable cap and helical thread proxy."""

from dataclasses import dataclass
from math import isfinite, tau


@dataclass(frozen=True)
class BottleObject:
    radius_m: float = 0.020
    body_height_m: float = 0.080
    cap_radius_m: float = 0.026
    cap_height_m: float = 0.025
    cap_mass_kg: float = 0.026
    pitch_m: float = 0.009
    max_cap_scale: float = 1.12

    def __post_init__(self):
        if any(not isfinite(value) or value <= 0 for value in vars(self).values()):
            raise ValueError("Bottle dimensions, mass and thread pitch must be finite and positive")
        if self.max_cap_scale < 1 or self.cap_radius_m <= self.radius_m:
            raise ValueError("Expected a cap wider than the bottle and a size scale covering the nominal cap")

    def attach(self, spec, cap_center):
        import mujoco

        cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
        body = spec.worldbody.add_body(name="bottle", pos=cap_center)
        body.add_geom(
            name="bottle_shell", type=cylinder,
            pos=[0, 0, -(self.body_height_m + self.cap_height_m) / 2 - 0.002],
            size=[self.radius_m, self.body_height_m / 2, 0], rgba=[0.22, 0.46, 0.52, 1],
        )
        thread = body.add_body(name="thread_carrier", mass=0.004, inertia=[2e-6, 2e-6, 2e-6],
                               explicitinertial=True)
        thread.add_joint(name="thread_turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                         damping=0.00015, armature=1e-5)
        thread.add_joint(name="thread_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                         damping=0.03, armature=0.0005)
        cap = spec.worldbody.add_body(name="cap", pos=cap_center)
        cap.add_freejoint(name="cap_free")
        cap.add_geom(
            name="cap_shell", type=cylinder, size=[self.cap_radius_m * self.max_cap_scale, self.cap_height_m / 2, 0],
            mass=self.cap_mass_kg, friction=[1.45, 0.012, 0.001], condim=4, rgba=[0.86, 0.41, 0.12, 1],
        )
        # Keep the light thread proxy from sagging under the free cap's mass.
        thread_solref = [0.004, 1]
        thread_solimp = [0.9995, 0.9995, 0.001, 0.5, 2]
        spec.add_equality(
            name="thread_pitch", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
            name1="thread_slide", name2="thread_turn", active=True,
            data=[0, self.pitch_m / tau, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            solref=thread_solref, solimp=thread_solimp,
        )
        spec.add_equality(
            name="cap_engaged", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="cap", name2="thread_carrier", active=True, solref=thread_solref, solimp=thread_solimp,
            data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.08],
        )
