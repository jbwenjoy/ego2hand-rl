import json,hashlib
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as E
root=Path("runs/nonbottle_compiled_blind_v1")
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
names={}
with ZipFile("runs/hocap_carton_catalog_v1/objects_info.xlsx") as z:
 n={"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
 ss=["".join(i.itertext()) for i in E.fromstring(z.read("xl/sharedStrings.xml"))] if "xl/sharedStrings.xml" in z.namelist() else []
 for r in E.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//x:row",n):
  vals=[ss[int("".join(c.itertext()))] if c.get("t")=="s" else "".join(c.itertext()) for c in r]
  if len(vals)>=2:names[vals[0]]=vals[1]
locks=read(root/"predictions_lock.json");cases=read(root/"source_selection.json")["cases"]
assert sha(root/"frozen.json")==locks["protocol"] and sha(root/"source_selection.json")==locks["source"]
rows=[]
for c in cases:
 oid=c["object"];d=root/"compiled"/oid;pred=d/"prediction.json";assert locks["files"][oid]==sha(pred)
 for phase,r in read(d/"results.json").items():
  g=r["prediction"];a=r["actual"];assert g==read(pred)["windows"][phase]
  rows.append(dict(object=oid,name=names[oid],seq=c["sequence"],phase=phase,frames=[c["windows"][phase][k] for k in ["first","last"]],pred=[g["mm"],g["deg"]],actual=[a["peak_drift_mm"],a["peak_rotation_deg"]],admit=g["stable"],stable=r["stable"],parts=len(read(pred)["vertices"]),footprint=c["source_footprint_ratio"][phase],reset_dz_mm=a["reset_dz_mm"]))
def counts(rows):
 return dict(n=len(rows),correct=sum(r["admit"]==r["stable"] for r in rows),unsafe_admit=sum(r["admit"] and not r["stable"] for r in rows),false_reject=sum(not r["admit"] and r["stable"] for r in rows),admit=sum(r["admit"] for r in rows),stable=sum(r["stable"] for r in rows))
stats=counts(rows);(root/"report.json").write_text(json.dumps(dict(all=stats,before=counts([r for r in rows if r["phase"]=="before"]),after=counts([r for r in rows if r["phase"]=="after"]),rows=rows),ensure_ascii=False,indent=2),encoding="utf8")
print(stats)
for r in rows:print(r["object"],r["name"],r["phase"],[round(i,2) for i in r["pred"]],[round(i,2) for i in r["actual"]])

