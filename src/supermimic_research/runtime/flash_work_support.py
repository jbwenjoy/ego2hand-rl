"""Load finite work-board tiles with their authored dimensions in FlashCHORD v0.4."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def load_support(builder, path, physics):
    from flash_chord.scene.support import add_support_surfaces, SupportBinding
    from flash_chord.scene.collision import ShapeSpan
    if "work_support_names" not in physics:
        return add_support_surfaces(builder,path)
    import warp as wp
    from pxr import Usd
    stage=Usd.Stage.Open(str(path))
    prims=list(stage.Traverse())
    names=["Table",*physics["work_support_names"]]
    if [p.GetName() for p in prims]!=names or prims[0].GetTypeName()!="Cube":
        raise ValueError("Expected the registered table and work-surface shapes")
    q0,d0,s0=builder.joint_coord_count,builder.joint_dof_count,builder.shape_count
    body=builder.add_body(is_kinematic=True,label="support")
    for p in prims:
        center=np.asarray(p.GetAttribute("xformOp:translate").Get(),float)
        if p.GetTypeName()=="Mesh":
            import newton
            vertices=np.asarray(p.GetAttribute("points").Get(),dtype=np.float32)
            indices=np.asarray(p.GetAttribute("faceVertexIndices").Get(),dtype=np.int32)
            counts=np.asarray(p.GetAttribute("faceVertexCounts").Get(),dtype=int)
            if (vertices.ndim!=2 or vertices.shape[1]!=3 or not np.isfinite(vertices).all() or
                    not np.isfinite(center).all() or not len(indices) or len(indices)!=3*len(counts)
                    or not (counts==3).all() or indices.min()<0 or indices.max()>=len(vertices)):
                raise ValueError("Invalid triangulated work-surface mesh")
            builder.add_shape_mesh(body,xform=wp.transform(wp.vec3(*center),wp.quat_identity()),
                                   mesh=newton.Mesh(vertices,indices),label=p.GetName())
            continue
        if p.GetTypeName()!="Cube":
            raise ValueError(f"Unsupported work surface {p.GetTypeName()}")
        scale=p.GetAttribute("xformOp:scale").Get()
        half=float(p.GetAttribute("size").Get())*.5*np.asarray(scale if scale is not None else [1.,1.,1.],float)
        if not np.isfinite(center).all() or not np.isfinite(half).all() or not (half>0).all():
            raise ValueError("Invalid work support box dimensions")
        i=builder.add_shape_box(body,xform=wp.transform(wp.vec3(*center),wp.quat_identity()),
                                hx=half[0],hy=half[1],hz=half[2],label=p.GetName())
        np.testing.assert_allclose(builder.shape_scale[i],half,atol=1e-7,rtol=0)
    if builder.joint_coord_count!=q0+7 or builder.joint_dof_count!=d0+6:
        raise ValueError("Unexpected kinematic support root")
    return SupportBinding(body,tuple(range(q0,q0+7)),tuple(range(d0,d0+6)),ShapeSpan(s0,builder.shape_count))


def setup_scene(*,parquet,**kwargs):
    from flash_chord.scene import builder
    from flash_chord.scene.setup import setup_scene as upstream
    manifest=Path(parquet).with_name("export.json")
    physics=json.loads(manifest.read_bytes())["physics"] if manifest.is_file() else {}
    if "work_support_names" not in physics:
        return upstream(parquet=parquet,**kwargs)
    with patch.object(builder,"add_support_surfaces",lambda b,p:load_support(b,p,physics)):
        return upstream(parquet=parquet,**kwargs)
