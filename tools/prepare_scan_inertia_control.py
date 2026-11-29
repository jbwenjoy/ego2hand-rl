"""Fork a single-rigid-object reference with inertial properties from its watertight scan."""
import argparse
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import trimesh

from prepare_hocap_flashchord import write_assets
from supermimic_research.assets.mesh import longitudinal_convex_parts
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def prepare(source_root, destination, compound=False):
    original, = source_root.rglob("export.json")
    old = json.loads(original.read_bytes())
    source_asset, = source_root.rglob("object.urdf")
    asset = destination / source_asset.parent.relative_to(source_root)
    manifest = destination / original.relative_to(source_root)
    mesh = trimesh.load_mesh(source_asset.with_name("visual.obj"),process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:
        raise ValueError("Uniform-density volume integration requires an oriented watertight scan")
    phy = old["physics"]
    mass = phy["mass_kg"]
    mesh.density = mass / mesh.volume
    destination.mkdir(parents=True, exist_ok=False)
    write_assets(asset, old["object_id"], source_asset.with_name("visual.obj"), source_asset.with_name("collision.obj"),
                 mass, mesh.center_mass, mesh.moment_inertia)
    asset_names=["visual.obj","collision.obj","object.urdf"]
    if compound:
        urdf=ET.parse(asset/"object.urdf")
        link=urdf.getroot().find("link")
        link.remove(link.find("collision"))
        for i, part in enumerate(longitudinal_convex_parts(mesh,12)):
            filename=f"part_{i:02d}.obj"
            part.export(asset/filename,digits=12)
            asset_names.append(filename)
            collision=ET.SubElement(link,"collision",name=f"part_{i:02d}")
            ET.SubElement(ET.SubElement(collision,"geometry"),"mesh",filename=filename,scale="1 1 1")
        ET.indent(urdf.getroot())
        urdf.write(asset/"object.urdf",encoding="utf-8",xml_declaration=True)
    for path in (original.with_name("reference_inputs.npz"), original.with_name("source_relations.npz"),
                 next(source_root.rglob("*_support.usda"))):
        target = destination / path.relative_to(source_root)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    stage, = destination.rglob("*_support.usda")
    manifest_data = dict(old, arrays=file_pin(manifest.with_name("reference_inputs.npz")), support=file_pin(stage),
                         asset_pins=[file_pin(asset/name) for name in asset_names],
                         physics=dict(phy,com_body_m=mesh.center_mass.tolist(),inertia_body_kg_m2=mesh.moment_inertia.tolist(),
                                      material_hypotheses=dict(mass_kg=mass, measured=False, uniform_watertight_scan=True)),
                         inertia_control=dict(original_manifest=file_pin(original),tool=file_pin(__file__),
                             collision="twelve longitudinal convex parts" if compound else "single source hull",
                             scope="Keep nominal mass, source reference, normalization radius, contact materials and reset pose fixed."))
    write_json(manifest,manifest_data)
    print(manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--compound",action="store_true")
    args=p.parse_args()
    prepare(args.source.resolve(),args.destination.resolve(),args.compound)
