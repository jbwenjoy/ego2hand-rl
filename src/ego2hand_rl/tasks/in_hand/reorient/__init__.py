"""Reorient a grasped object to a commanded pose."""

from .task import TASK, ReorientCfg, ReorientEnv

REORIENT = TASK
__all__ = ["TASK", "REORIENT", "ReorientCfg", "ReorientEnv"]
