"""Plot the registered budget endpoints and their measured deployment costs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(report, output):
    data = json.loads(report.read_bytes())
    methods = ["cold", "shared", "shared_world_model"]
    names = ["Per-demo cold start", "Shared policy", "Shared + world model"]
    colors = ["#37638c", "#ca6e32", "#267765"]
    fig, (cost, coverage) = plt.subplots(2, 1, figsize=(8.1, 6.6), layout="constrained")
    for method, name, color in zip(methods, names, colors):
        curve = data["cost_curves"][method]
        cost.plot([p["allocated_measured_seconds"]/60 for p in curve],
                  [p["unique_qualified_so_far"] for p in curve], "o-", color=color, lw=2,
                  label=name, markersize=5, alpha=.92)
    cost.set(xlabel="Allocated measured wall time (minutes)", ylabel="Qualified demonstrations",
             yticks=[0, 1, 2, 3], ylim=(-.17, 3.1), title="Strict yield across five adaptation budgets")
    cost.legend(loc="upper left", frameon=False)
    objects = ["G09_1", "G19_3", "G21_2"]
    for i, (method,color) in enumerate(zip(methods,colors)):
        rows = {r["object"]: r for r in data["rows"] if r["method"]==method and r["step"]==418560}
        y = np.arange(3) + (i-1)*.23
        pct = [100*rows[o]["executed"]/rows[o]["requested"] for o in objects]
        bars = coverage.barh(y,pct,.19,color=color)
        coverage.bar_label(bars, [f'{rows[o]["executed"]}/{rows[o]["requested"]}' for o in objects],padding=4,fontsize=8)
    coverage.set(yticks=np.arange(3),yticklabels=["Candy box","Deodorant","Playing cards"],
                 xlabel="Original control intervals executed (%)",xlim=(0,100),
                 title="From-frame-zero coverage after 418,560 target steps")
    coverage.invert_yaxis()
    for ax in (cost,coverage):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="x",alpha=.15)
    output.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(output,dpi=170)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(args.report,args.output)
