"""Strict JSON records with explicit NumPy scalar support;never array coercion."""
import json
from pathlib import Path
import numpy as np


def scalar(value):
    if isinstance(value,np.bool_):return bool(value)
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,(np.float16,np.float32,np.float64)):return float(value)
    if isinstance(value,np.str_):return str(value)
    raise TypeError('Unsupported research JSON value: '+type(value).__name__)


def write_json(path,value):
    text=json.dumps(value,indent=2,allow_nan=False,default=scalar)+'\n'
    Path(path).write_text(text,encoding='utf-8')


def write_json_atomic(path, value):
    """Replace a JSON document only after the new contents are complete."""
    import os
    from tempfile import NamedTemporaryFile

    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False, default=scalar) + "\n"
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
