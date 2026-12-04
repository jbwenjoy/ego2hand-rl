"""Interpolate a named joint reference with bounded residual corrections."""


class JointResidualController:
    def __init__(self, actuator, limits, scale, substeps):
        self.actuator = list(actuator)
        self.low, self.high = limits.unbind(-1)
        self.scale = scale
        self.substeps = substeps

    def commands(self, actions, left, right, initial_ctrl):
        result = initial_ctrl.clone()
        offset = self.scale * actions
        delta = right - left
        for step in range(self.substeps):
            named = left + (step / self.substeps) * delta + offset
            result[:, self.actuator] = named.clamp(self.low, self.high)
            yield result, None
