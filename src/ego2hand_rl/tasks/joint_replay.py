"""Compatibility imports for the historical tracking protocol."""

from .tracking.protocols.joint_replay import reference_controls, prepare_g2, replay_g2

__all__ = ['reference_controls', 'prepare_g2', 'replay_g2']
