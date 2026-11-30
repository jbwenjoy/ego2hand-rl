"""Save and restore owned tensor state without changing its storage."""


def snapshot(owner, names):
    result = {}
    for name in names:
        value = getattr(owner, name)
        result[name] = None if value is None else value.detach().cpu().clone()
    return result


def restore(owner, names, saved):
    if set(saved) != set(names):
        raise ValueError("Checkpoint state fields do not match the runtime")
    for name in names:
        target, value = getattr(owner, name), saved[name]
        if target is None and value is None:
            continue
        if target is None or value is None or target.shape != value.shape or target.dtype != value.dtype:
            raise ValueError(f"Checkpoint tensor {name} has the wrong shape or dtype")
        target.copy_(value)
