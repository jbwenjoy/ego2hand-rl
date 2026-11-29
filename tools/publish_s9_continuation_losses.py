"""Publish a mobile-readable loss video while the SDK continuation is running (WSL)."""
import argparse
from datetime import datetime
import fcntl
import json
import math
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont


COLORS={"cold":"#176a61","warm":"#b65325"}


def read(path):
    return json.loads(path.read_bytes())


def collect(out):
    first=read(out.parent/"s9_sdk_training_pair_v1/loss_series.json")
    curves={k:{int(r["step"]):r for r in rows} for k,rows in first.items()}
    for j in read(out/"jobs.json"):
        if not j["job"].endswith("_train"):continue
        command=j["command"]
        path=Path(command[command.index("--out")+1])/"learner_metrics.jsonl"
        if not path.is_file():continue
        arm=j["job"].split("_")[0]
        for line in path.read_bytes().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue  # A writer can be between writes.
            fields={k:r["metrics"].get(f"sac/{k}_loss_mean_per_update") for k in ("actor","critic","temperature")}
            curves[arm][r["step"]]=dict(step=r["step"],**fields)
    return {k:[v[i] for i in sorted(v)] for k,v in curves.items()}


def publish(out,curves):
    W,H=720,990
    font=lambda px:ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc",px)
    big,medium,small=font(33),font(25),font(19)
    img=Image.new("RGB",(W,H),"#ffffff");draw=ImageDraw.Draw(img)
    draw.text((40,17),"可可粉罐 · FlashSAC 续训",font=big,fill="#22363d")
    end=max(x[-1]["step"] for x in curves.values())
    for a,x,label in (("cold",44,"从零训练"),("warm",364,"旧共享权重微调")):
        draw.text((x,75),f"{label}  {curves[a][-1]['step']/1e4:.1f} 万步",font=small,fill=COLORS[a])
    draw.text((42,116),"竖线为续训起点 418,560 步",font=small,fill="#536974")
    for i,(metric,label) in enumerate((("actor","策略损失  Actor"),("critic","价值损失  Critic"),("temperature","熵温度损失  Temperature"))):
        y0=202+i*239; y1=y0+151; x0,x1=94,679
        draw.text((41,y0-45),label,font=medium,fill="#22363d")
        series={}
        for arm,v in curves.items():
            points=np.array([(r["step"],r[metric]) for r in v if r[metric] is not None and math.isfinite(r[metric])])
            series[arm]=(points[:,0],points[:,1])
        lo=min(arr.min() for _,arr in series.values());hi=max(arr.max() for _,arr in series.values())
        pad=max(.0001,.05*(hi-lo));lo-=pad;hi+=pad
        def px(t):return x0+(x1-x0)*t/end
        def py(t):return y1-(y1-y0)*(t-lo)/(hi-lo)
        for t in np.linspace(lo,hi,4):
            draw.line((x0,py(t),x1,py(t)),fill="#e2e8e7")
            draw.text((x0-8,py(t)),f"{t:.3f}" if metric=="temperature" else f"{t:.2f}",font=small,anchor="rm",fill="#4a5b61")
        draw.line((px(418560),y0,px(418560),y1),fill="#879297",width=2)
        for arm,(xs,ys) in series.items():
            raw=list(zip(px(xs),py(ys)))
            draw.line(raw,fill="#b9d5d1" if arm=="cold" else "#eed1c0",width=1)
            avg=np.convolve(ys,np.ones(7)/7,"valid")
            draw.line(list(zip(px(xs[6:]),py(avg))),fill=COLORS[arm],width=4)
        for t in np.linspace(0,end,5):
            draw.text((px(t),y1+5),f"{t/1e4:.1f}",font=small,anchor="mt",fill="#4a5b61")
    draw.text((44,913),"横轴为累计环境步（万） · 粗线为 7 点滑动均值",font=small,fill="#4a5b61")
    draw.text((44,950),"日志更新时间  "+datetime.now().strftime("%Y-%m-%d %H:%M:%S"),font=small,fill="#4a5b61")
    tmp=out/"loss_latest.part.mp4"
    with imageio.get_writer(tmp,fps=2,codec="libx264",pixelformat="yuv420p",macro_block_size=1,
            output_params=["-threads","1","-movflags","+faststart"]) as writer:
        for _ in range(10):writer.append_data(np.asarray(img))
    tmp.replace(out/"loss_latest.mp4")
    img.save(out/"loss_latest.png")


def main(out,watch):
    previous=None
    while True:
        curves=collect(out)
        mark=tuple(v[-1]["step"] for v in curves.values())
        if mark!=previous:
            publish(out,curves);previous=mark
        if not watch or (out/"finished.json").exists():return
        # The training coordinator holds this advisory lock until exit.
        with (out/".lock").open("a") as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:return
        time.sleep(60)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("--watch",action="store_true")
    a=p.parse_args();main(a.out,a.watch)
