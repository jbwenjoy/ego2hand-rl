"""Compare the same convex collision hull against coincident box-top and plane supports."""
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import mujoco
import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from compare_deodorant_depth_table import passive
from supermimic_research.runtime import flash_relations

BASE = Path("runs/deodorant_table_validation_v1")
OUT = Path("runs/deodorant_contact_manifold_v1")
original_orient = flash_relations.orient_exported_table


def plane_support(setup, parquet):
    original_orient(setup, parquet)
    model = setup.scene.model
    shape, = setup.scene.support.shapes.ids()
    kind = model.shape_type.numpy()
    assert kind[shape] == newton.GeoType.BOX
    size = model.shape_scale.numpy()
    xf = model.shape_transform.numpy()
    normal = Rotation.from_quat(xf[shape,3:]).apply([0.,0.,1.])
    xf[shape,:3] += normal * size[shape,2]
    kind[shape] = newton.GeoType.PLANE
    size[shape] = 0.
    bodies = model.shape_body.numpy()
    model.body_shapes[int(bodies[shape])] = [s for s in model.body_shapes[int(bodies[shape])] if s != shape]
    model.body_shapes[-1] = [*model.body_shapes.get(-1, []), shape]
    bodies[shape] = -1
    model.shape_body.assign(bodies)
    model.shape_type.assign(kind)
    model.shape_transform.assign(xf)
    model.shape_scale.assign(size)


def main():
    wp.set_device("cpu")
    OUT.mkdir(exist_ok=True)
    for record in sorted(BASE.glob("subject*/results.json")):
        study = json.loads(record.read_bytes())
        parquet, = record.parent.rglob("data.parquet")
        coef = np.array(study["coeff"])
        ref = np.load(parquet.with_name("reference_inputs.npz"))
        report = {}
        for phase, row in study["windows"].items():
            i = list(ref["frames"]).index(row["frames"][0])
            pose = np.r_[ref["object_body_position"][i,0],ref["object_body_wxyz"][i,0,[1,2,3,0]]]
            report[phase] = {}
            for mode in ("box","plane"):
                trace = []
                ctx = patch.object(flash_relations, "orient_exported_table", plane_support) if mode=="plane" else nullcontext()
                with ctx:
                    sim = passive(parquet,coef,6,dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose,trace=trace,verify_support=mode)
                counts = np.array([sum(np.array(s["loads_N"])>.01) for s in trace])
                sim["loaded_count_histogram"] = np.bincount(counts).tolist()
                sim["stationary"] = sim["peak_rotation_deg"]<=5 and sim["peak_drift_mm"]<=5
                if mode=="box":
                    np.testing.assert_allclose(sim["peak_rotation_deg"],row["depth_touch"]["peak_rotation_deg"],atol=.03)
                report[phase][mode]=sim
                print(record.parent.name,phase,mode,sim,flush=True)
        (OUT/(record.parent.name+".json")).write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()


