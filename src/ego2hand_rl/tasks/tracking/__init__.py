"""Reference tracking family and historical floating-hand imports."""

__all__ = ["TRACKING", "TrackingCfg", "TrackingRewards", "evaluate", "make_env", "observations"]


def __getattr__(name):
    if name == "TRACKING":
        from .floating_hand import TASK

        return TASK
    if name in ("TrackingCfg", "make_env", "observations"):
        from . import floating_hand

        return getattr(floating_hand, name)
    if name in ("TrackingRewards", "evaluate"):
        from . import rewards

        return getattr(rewards, name)
    raise AttributeError(name)
