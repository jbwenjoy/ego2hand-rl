"""Score a previously frozen digit-exchange window on independent command replay."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def score(directory, reference, recipe_path, eligibility_path):
    def read(path):
        return json.loads(path.read_bytes())
    report=read(directory/"result.json")
    recipe=read(recipe_path); eligibility=read(eligibility_path)
    if eligibility["rule"]["sha256"]!=file_pin(recipe_path)["sha256"]:
        raise ValueError("Eligibility and score use different frozen rules")
    if report["reference"]["sha256"]!=file_pin(reference)["sha256"]:
        raise ValueError("Reference mismatch")
    binding=report["contact_binding"]; limits=recipe["criteria"]; phys=report["physics"]
    n=phys["executed"]; bw=binding["mass_kg"]*9.81
    with np.load(reference.with_name("reference_inputs.npz")) as z:
        frames=z["frames"]; target=Rotation.from_quat(z["object_body_wxyz"][:n+1,0],scalar_first=True)
    if frames[[0,-1]].tolist()!=recipe["frames"] or not np.all(np.diff(frames)==1):
        raise ValueError("Source-clock mismatch")
    with np.load(directory/"trace.npz") as tr:
        contacts=tr["substep_contacts"].reshape(n,40,6)
        actual=Rotation.from_quat(tr["body_q"][:,binding["object_body"],3:])
        angles=np.rad2deg((target.inv()*actual).magnitude())
        rows=tr["contact_rows"]; offsets=tr["contact_offsets"]
        if len(offsets)!=n*40+1 or offsets[-1]!=len(rows):raise ValueError("Contact trace length mismatch")
        clock=np.repeat(np.arange(n*40),np.diff(offsets))//40
        a,b=rows[:,:2].T
        object_a=np.isin(a,binding["object_shapes"]); object_b=np.isin(b,binding["object_shapes"])
        loads=[]
        for ids in binding["digit_shapes"]:
            mask=(object_a&np.isin(b,ids))|(object_b&np.isin(a,ids))
            loads.append(np.bincount(clock[mask],weights=rows[mask,-1],minlength=n)/(40*bw))
    loads=np.stack(loads,axis=1)
    labels=("thumb","index","middle","ring","little")
    lead=labels.index(limits["lead_digit"]); late=labels.index(limits["late_digit"])
    anchor_values=[]
    for start,end in recipe["anchors"]:
        ids=np.flatnonzero((frames[1:n+1]>=start)&(frames[1:n+1]<=end))
        anchor_values.append(dict(source_frames=[start,end],seen=int(len(ids)),expected=int(end-start+1),
              mean_bodyweights=loads[ids].mean(axis=0).tolist() if len(ids) else None,
              loaded_counts=(loads[ids]>=limits["min_digit_load_bodyweights"]).sum(axis=0).tolist()))
    before,after=anchor_values
    anchor_complete=all(x["seen"]==x["expected"] for x in anchor_values)
    exchange=bool(anchor_complete and before["mean_bodyweights"][lead]>after["mean_bodyweights"][lead]
                  and before["mean_bodyweights"][late]<after["mean_bodyweights"][late])
    window=phys["sdk_wrist_relative_object_orientation"]; intervals=window["intervals"]
    start,end=recipe["anchors"][0][0],recipe["anchors"][1][-1]
    if window["source_frames"]!=[start,end]:raise ValueError("Window mismatch")
    within=(frames[:n]>=start)&(frames[:n]<end)
    summary=contacts.mean(axis=1)
    supported=np.count_nonzero(within&(summary[:,0]>=limits["minimum_hand_load_bodyweights"]*bw)
                               &(summary[:,1]<limits["maximum_table_load_bodyweights"]*bw))
    gates=dict(eligible=eligibility["eligible"],complete=n==limits["executed"] and not phys["stop"]["failed"],
        replay=report["repeat_exact"],position=phys["position_rms_prefix_mm"]<=limits["position_rms_max_mm"],
        rotation=np.sqrt(np.mean(angles**2))<=limits["rotation_rms_max_deg"],
        tip=phys["human_tip_rms_prefix_mm"]<=limits["fingertip_rms_max_mm"],
        object_penetration=phys["max_object_penetration_mm"]<=limits["maximum_object_penetration_mm"],
        self_penetration=phys["max_self_penetration_mm"]<=limits["maximum_self_penetration_mm"],
        joint_limits=np.rad2deg(contacts[:,:,5].max())<=limits["maximum_joint_excursion_deg"],
        support=window["complete"] and supported/intervals>=limits["minimum_supported_fraction"],
        orientation=window["complete"] and window["rotation_rmse_deg"]<=limits["relative_orientation_rms_max_deg"],
        anchor_loads=anchor_complete and min(before["loaded_counts"][lead],after["loaded_counts"][late])>=limits["minimum_loaded_intervals_each_anchor"],
        digit_exchange=exchange)
    write_json(directory/"qualification.json",dict(qualified=bool(all(gates.values())),gates={k:bool(v) for k,v in gates.items()},
               evaluated_prefix_intervals=n,digit_order=labels,anchors=anchor_values,supported_intervals=int(supported),
               intended_intervals=intervals,observed_intervals=window["observed_intervals"],source_bound_rules=file_pin(recipe_path),
               replay_report=file_pin(directory/"result.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("directory","reference","recipe","eligibility"):p.add_argument(key,type=Path)
    a=p.parse_args()
    score(a.directory,a.reference,a.recipe,a.eligibility)
