"""Measure frame-zero signed distances in each compiled scene before applying control."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from probe_flash_wuji_replay import rebuilt
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def inspect(parquet, checkpoint, profile):
    env = rebuilt(parquet, checkpoint, True, sim_profile=profile)
    model = env.solver.mj_model
    d = mujoco.MjData(model)
    env.solver._update_mjc_data(d,env.model,env.state_0)
    mujoco.mj_forward(model,d)
    export = json.loads(parquet.with_name("export.json").read_bytes())
    obj = export["object_id"]
    obj_body = model.body(f"{obj}_{obj}").id
    table_body = model.body("support").id
    def collision_geom(body):
        geom, = [i for i in range(model.ngeom) if model.geom_bodyid[i]==body
                 and (model.geom_contype[i] or model.geom_conaffinity[i])]
        return geom
    table, item = collision_geom(table_body), collision_geom(obj_body)
    height = d.geom_xpos[table,2]+model.geom_size[table,2]
    np.testing.assert_allclose(height, export["physics"]["table"]["z_intercept_m"], atol=1e-6, rtol=0)
    with np.load(parquet.with_name("reference_inputs.npz")) as ref:
        np.testing.assert_allclose(d.xpos[obj_body],ref["object_body_position"][0,0],atol=5e-7,rtol=0)
    mesh = model.geom_dataid[item]
    start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    world = model.mesh_vert[start:start+count] @ d.geom_xmat[item].reshape(3,3).T + d.geom_xpos[item]
    depths = dict(hand_self=0., hand_object=0., hand_table=0., object_table=0.)
    for c in d.contact:
        ids = {int(c.geom1), int(c.geom2)}
        if table in ids:
            key = "object_table" if item in ids else "hand_table"
        else:
            key = "hand_object" if item in ids else "hand_self"
        depths[key]=max(depths[key],-float(c.dist)*1000)
    return dict(reference=file_pin(parquet), sequence=export["original_sequence"], object=obj,
                table_height_m=float(height), lowest_object_vertex_above_table_mm=float((world[:,2].min()-height)*1000),
                penetration_mm=depths)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    wp.set_device("cpu")
    rows = [inspect(path,args.checkpoint,"supermimic_research.runtime.phase2_contact.Hand12Carton6Config")
            for path in sorted(args.cohort.rglob("data.parquet"))]
    write_json(args.out,rows)
    for r in rows:
        print(r["sequence"],r["penetration_mm"],flush=True)
