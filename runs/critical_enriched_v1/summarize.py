from pathlib import Path
from collections import Counter
import json,hashlib
import numpy as np
from zipfile import ZipFile
from xml.etree import ElementTree as E
BASE=Path("runs/critical_enriched_v1")
read=lambda p:json.loads(p.read_bytes())
names={}
with ZipFile("runs/hocap_carton_catalog_v1/objects_info.xlsx") as z:
 ns={"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"};ss=["".join(i.itertext()) for i in E.fromstring(z.read("xl/sharedStrings.xml"))]
 for r in E.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//x:row",ns):
  c=[ss[int("".join(v.itertext()))] if v.get("t")=="s" else "".join(v.itertext()) for v in r]
  if len(c)>=2:names[c[0]]=c[1]
def measure(rows):
 out=dict(windows=len(rows),unstable=sum(not r["stable"] for r in rows),intercepted=sum(not r["admit"] and not r["stable"] for r in rows),missed=sum(r["admit"] and not r["stable"] for r in rows),falsely_rejected=sum(not r["admit"] and r["stable"] for r in rows),admitted=sum(r["admit"] for r in rows),objects=len({r["object"] for r in rows}),recordings=len({r["sequence"] for r in rows}),episodes=len({(r["sequence"],r["object"],*r["episode"]) for r in rows}))
 return out

def run(root):
 locks=read(root/"two_stage_lock.json");assert locks["screen_sha"]==hashlib.sha256((root/"screen_lock.json").read_bytes()).hexdigest()
 rows=read(root/"outcomes.json");raw=read(root/"screen_lock.json")["rows"];assert len(raw)==len(rows)==len(locks["decisions"])
 for i,(x,r) in enumerate(zip(raw,rows)):
  assert all(r[k]==v for k,v in x.items()) and locks["decisions"][i]["exact"]==r["exact"] and locks["decisions"][i]["admit"]==r["admit"]
  assert 4<=max(r["first_stage"])<=5 and r["admit"]==(max(r["exact"]["mm"],r["exact"]["deg"])<=5)
  r["name"]=names.get(r["object"],r["object"])
 stats=measure(rows)
 return dict(total=stats,phases={p:measure([r for r in rows if r["phase"]==p]) for p in ("before","after")},setup_s=sum(locks["compile_seconds"].values()),native_rollouts_s=sum(r["exact"]["run_seconds"] for r in rows),rows=rows)
def main():
 result={}
 for key,r in [("new_recordings",BASE),("new_actions_in_prior_recordings",BASE/"reserve")]:
  if (r/"outcomes.json").is_file():result[key]=run(r)
 (BASE/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
 lines=["# 临界窗口的两级准入盲测","","固定筛查放行且预测位移 ≥4 mm 或相对转角 ≥4° 才入选。初筛、真实初态原生复验与训练后端均以 0.2 秒内峰值同时 ≤5 mm、≤5° 为稳定。阈值包含等号。入组只依赖源数据与初筛，复验保留训练侧编译凸包及实际初始贴桌状态。采用源运动事件附近真实示范帧，兼顾抓前与放手后；不以合成扰动冒充真实数据。","","|来源|阶段|临界数|实测超限|复验拦回|仍误放|新增误拒|","|---|---|---:|---:|---:|---:|---:|"]
 for k,v in result.items():
  name="全新录像" if k=="new_recordings" else "旧录像中的全新动作"
  for ph,stats in [*v["phases"].items(),("all",v["total"])]:
   lines.append(f"|{name}|"+dict(before="抓前",after="放手后",all="合计")[ph]+"|"+"|".join(str(stats[i]) for i in ["windows","unstable","intercepted","missed","falsely_rejected"])+"|")
 lines+=["","## 逐窗判断","","下列峰值依次以 mm 和 ° 表示。","", "|来源|录像及物体|源帧|阶段|初筛|真实初态复验|训练后端|结果|","|---|---|---|---|---:|---:|---:|---|"]
 for k,v in result.items():
  name="新录像" if k=="new_recordings" else "不重叠动作"
  for r in v["rows"]:
   fmt=lambda a:" / ".join(f"{x:.2f}" for x in a)
   verdict=("拦回" if not r["stable"] else "误拒") if not r["admit"] else ("误放" if not r["stable"] else "正确放行")
   lines.append(f"|{name}|{r['sequence']} · {r['name']} ({r['object']})|{r['first']}–{r['last']}|"+("抓前" if r["phase"]=="before" else "放手后")+f"|{fmt(r['first_stage'])}|{fmt([r['exact']['mm'],r['exact']['deg']])}|{fmt(r['actual'])}|{verdict}|")
 lines+=["","[全新录像协议](../runs/critical_enriched_v1/frozen.json) · [全新录像两级预测锁](../runs/critical_enriched_v1/two_stage_lock.json) · [逐项结果](../runs/critical_enriched_v1/report.json)"]
 if "new_actions_in_prior_recordings" in result:lines[-1]+=" · [备用层预登记](../runs/critical_enriched_v1/reserve/protocol.json) · [备用层两级预测锁](../runs/critical_enriched_v1/reserve/two_stage_lock.json)"
 Path("docs/enriched-critical-retest.md").write_text("\n".join(lines)+"\n",encoding="utf8")
 for k,v in result.items():print(k,v["total"],v["phases"],"cost",v["setup_s"],v["native_rollouts_s"])
if __name__=="__main__":main()
