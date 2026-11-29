import json
from pathlib import Path
import numpy as np
root=Path("runs/deodorant_contact_manifold_v1")
lines=["# 止汗棒底面与接触点对照","","三条 HO-Cap 右手示范，抓前和放后各 0.2 秒。每项记录窗口内峰值位移 mm、转角 ° 和同时至少两点承重的子步数（每点法向载荷大于 0.01 N，共 240 步）。位移和转角同时不超过 5 mm、5° 为通过。参与者 3 为原划分的留出示范。对照锁定源姿态、贴桌初始化偏移、零初速、深度桌面的顶面、物体惯量及摩擦。平面法仅在远离桌边的这些窗口与有限桌面顶面等价。","","|参与者与窗口|单凸包＋盒桌|单凸包＋平面|等外形四块＋盒桌|等外形四块＋平面|扫描四块＋盒桌|扫描四块＋平面|","|---|---:|---:|---:|---:|---:|---:|"]
totals=np.zeros(6,int)
for p in sorted(root.glob("subject*.json")):
 a=json.loads(p.read_bytes());d=root/"compound"/p.stem
 b=json.loads((d/"comparison.json").read_bytes());c=json.loads((d/"plane.json").read_bytes())
 for phase in ("before","after"):
  row=[a[phase]["box"],a[phase]["plane"],b["split_hull"][phase],c["split_hull"][phase],b["split_scan"][phase],c["split_scan"][phase]]
  for r in row:
   for f in ("friction","solref","solimp","mass","inertia","dt"):
    np.testing.assert_allclose(r["fixture"][f],row[0]["fixture"][f],rtol=1e-6,atol=1e-9)
   assert r["reset_dz_mm"]==row[0]["reset_dz_mm"] and abs(r["initial_signed_gap_mm"])<.01
   assert sum(r["loaded_count_histogram"])==240
  totals+=[r["stationary"] for r in row]
  lines.append("|"+p.stem[8]+" "+{"before":"抓前","after":"放后"}[phase]+"|"+"|".join(f'{r["peak_drift_mm"]:.2f} / {r["peak_rotation_deg"]:.2f} / {sum(r["loaded_count_histogram"][2:])}' for r in row)+"|")
lines+=["|通过窗口|"+"|".join(f"{x}/6" for x in totals)+"|","","等外形四块由原凸包沿物体系 X=0、Z=0 切开，各块总体积与原凸包一致。扫描四块用同样两张切面裁切原扫描，再逐块取凸包。四块均在同一刚体上，已查验编译后碰撞形状数、摩擦、接触参数、质量、惯量及物理步长。","", "沿实测桌面法向以 0.5 mm 网格比较两网格的最低交点。距凸包最低点 3 mm 内的重叠区域算入统计。原扫描为数据集清理后的 10000 面版本。原始最低点误差小于 0.001 mm；局部高度差见[射线统计](../runs/deodorant_contact_manifold_v1/bottom.json)。"]
Path("docs/deodorant-contact-manifold.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("\n".join(lines[4:13]))
