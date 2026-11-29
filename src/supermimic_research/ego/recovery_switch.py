"""One-shot, causal rescue trigger for the S9 diagnostic."""
import numpy as np


class RecoverySwitch:
    def __init__(self, rule, exit_mode):
        self.rule=rule
        self.exit_rule=rule["exit_modes"][exit_mode]
        self.start=None
        self.end=None
        self.entry_count=0
        self.exit_count=0

    def update(self, i, *, tip_distance, relative_wrist_error, lift, hand_bw, table_bw):
        if self.start is None:
            p=self.rule
            eligible=(tip_distance<=p["source_tip_distance_max_m"] and relative_wrist_error>=p["wrist_object_error_min_m"]
                      and hand_bw<=p["entry_max_hand_vertical_bw"] and table_bw>=p["entry_min_table_vertical_bw"])
            self.entry_count=self.entry_count+1 if eligible else 0
            if self.entry_count>=p["entry_consecutive"]:
                self.start=i
        elif self.end is None:
            enough=(lift>=self.exit_rule["min_lift_m"] and hand_bw>=self.rule["exit_min_hand_vertical_bw"]
                    and abs(table_bw)<=self.rule["exit_max_abs_table_vertical_bw"])
            self.exit_count=self.exit_count+1 if enough else 0
            if self.exit_count>=self.exit_rule["consecutive"]:
                self.end=i
        return self.start is not None and self.end is None


def previous_vertical_load(recorder,substeps,weight):
    if len(recorder.contact_rows)<substeps:
        return 0.,0.
    rows=np.concatenate(recorder.contact_rows[-substeps:])
    a,b=rows[:,0],rows[:,1]
    sign=np.isin(a,recorder.object_ids).astype(float)-np.isin(b,recorder.object_ids)
    force_z=rows[:,8]*sign/(substeps*weight)
    return tuple(float(force_z[np.isin(a,ids)|np.isin(b,ids)].sum()) for ids in (recorder.hand_ids,recorder.support_ids))
