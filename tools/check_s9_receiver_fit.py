"""Check matched receiver branches and compare slip over equal post-handoff intervals."""
import argparse
import json
from pathlib import Path

import numpy as np

from report_s9_grasp_recovery import vertical_load
from supermimic_research.strict_json import write_json


def audit(run):
    rows=json.loads((run/"results.json").read_bytes())["rows"]
    saved=Path("runs/s9_rule_primary_v1")
    output=[]
    for end in sorted({r["handback"] for r in rows}):
        old,new=[next(r for r in rows if r["handback"]==end and r["receiver"]==name) for name in ("original","fitted")]
        neutral=next(p for p in saved.glob("012_*.json") if json.loads(p.read_bytes()).get("end")==end)
        with (np.load(run/f"original_{end}.npz") as a, np.load(run/f"fitted_{end}.npz") as b,
              np.load(neutral.with_suffix(".npz")) as original):
            for k in ("joint_q","joint_qd","body_q","body_qd","substep_contacts"):
                np.testing.assert_array_equal(a[k],original[k])
                stop=end*40 if k=="substep_contacts" else end+1
                np.testing.assert_array_equal(a[k][:stop],b[k][:stop])
            np.testing.assert_array_equal(a["actions"][:end],b["actions"][:end])
            np.testing.assert_array_equal(a["slip"][:end],b["slip"][:end])
            common=min(end+5,old["executed"],new["executed"])
            for r,t in ((old,a),(new,b)):
                hand,table=vertical_load(t)
                impulse,weighted=t["slip"][end:common].sum(0)
                assert r["repeat_exact"] and len(hand)==r["executed"] and common>end
                output.append(dict(receiver=r["receiver"],handback=end,executed=r["executed"],common_intervals=common-end,
                    mean_upward_hand_N=float(hand[end:common].mean()),mean_upward_table_N=float(table[end:common].mean()),
                    summed_hand_normal_impulse_Ns=float(impulse),contact_slip_rms_mm_s=1000*np.sqrt(weighted/impulse) if impulse>0 else None,
                    supported_after=r["supported_air_after"],available_after=r["remaining_source_air"],streak=r["raised_streak"],
                    release=r["physical"]["heldout_gates"]["release"],strict=r["physical"]["numerical_pass"],
                    full_position_rms_mm=r["metrics"]["full_position_rms_mm"],peak_mm=r["peak_lift_mm"],
                    box_penetration_mm=r["metrics"]["max_carton_penetration_mm"],self_penetration_mm=r["metrics"]["max_self_penetration_mm"]))
    write_json(run/"matched_audit.json",dict(rows=output,scope="Same initial branch state and controls through handback; old policy reproduced from original independent rule-test archives. Slip uses finite-substep tangential displacement of loaded hand-object material-point pairs weighted by their measured normal impulse."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    audit(p.parse_args().run)
