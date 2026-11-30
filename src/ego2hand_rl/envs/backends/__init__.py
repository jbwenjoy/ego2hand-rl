"""Select a physics runtime and report the effective solver settings."""

from dataclasses import dataclass
from importlib.metadata import version

@dataclass(frozen=True)
class BackendCfg:
    engine: str = "warp"
    nconmax: int = 128
    njmax: int = 384

    def __post_init__(self):
        if self.engine not in ("native", "warp", "isaac"):
            raise ValueError(f"Unknown physics backend {self.engine!r}")
        if any(type(value) is not int or value < 1 for value in (self.nconmax, self.njmax)):
            raise ValueError("Contact and constraint capacities must be positive integers")


def make_backend(model, cfg: BackendCfg, worlds: int, device: str):
    if cfg.engine == "native":
        from .native import NativeBackend

        return NativeBackend(model, worlds, device)
    if cfg.engine == "warp":
        from .warp import WarpBackend

        return WarpBackend(model, worlds, device, cfg.nconmax, cfg.njmax)
    raise ValueError(f"{cfg.engine!r} cannot integrate a compiled MuJoCo model")


def make_hand_backend(scene, cfg: BackendCfg, worlds: int, device: str):
    if cfg.engine == "isaac":
        from .isaac import IsaacHandPhysics

        return IsaacHandPhysics(scene, worlds, device)
    from .hand import HandPhysics

    return HandPhysics(scene, cfg, worlds, device)


def physics_metadata(model, engine: str, *, nconmax: int, njmax: int) -> dict:
    import mujoco

    opt = model.opt
    info = dict(
        engine=engine, mujoco=mujoco.mj_versionString(), timestep_s=float(opt.timestep),
        integrator=mujoco.mjtIntegrator(opt.integrator).name,
        solver=mujoco.mjtSolver(opt.solver).name, cone=mujoco.mjtCone(opt.cone).name,
        jacobian=mujoco.mjtJacobian(opt.jacobian).name,
        gravity=opt.gravity.tolist(), iterations=int(opt.iterations), tolerance=float(opt.tolerance),
        ls_iterations=int(opt.ls_iterations), ls_tolerance=float(opt.ls_tolerance),
        ccd_iterations=int(opt.ccd_iterations), impratio=float(opt.impratio),
        noslip_iterations=int(opt.noslip_iterations), disableflags=int(opt.disableflags),
        enableflags=int(opt.enableflags),
    )
    if engine == "warp":
        info.update(warp=version("mujoco-warp"), mjlab=version("mjlab"), nconmax=nconmax, njmax=njmax)
    return info
