import csv
import collections

from genname.surnames import COMPOUND

rows = [r for r in csv.reader(open("raw.csv", encoding="utf-8-sig"))][1:]
rows = [(name, prov, g) for name, prov, g in rows if g in ("男", "女")]

surname_set = set(
    n[0]
    for n, _, _ in rows
    if len(n) in (2, 3) and not any(n.startswith(s) for s in COMPOUND)
)

clean = []
excluded = []

for name, prov, g in rows:
    cs = next((s for s in COMPOUND if name.startswith(s)), None)
    if cs is not None and len(name) in (3, 4):
        clean.append((name, cs, name[len(cs):], g, f"复姓{len(name)}字"))
        continue
    if len(name) in (2, 3):
        clean.append((name, name[0], name[1:], g, f"单姓{len(name)}字"))
        continue
    if len(name) == 4:
        if name[0] in surname_set and name[1] in surname_set:
            clean.append((name, "", name[2:], g, "双姓拼接采名"))
            excluded.append((name, g, "双姓拼接（后两字已用作名样本）"))
        else:
            excluded.append((name, g, "单姓四字名（非双姓）"))
        continue
    excluded.append((name, g, "长度超过4字"))

clean_dedup = {}
for name, s, given, g, src in clean:
    clean_dedup.setdefault((s, given, g, src), name)

with open("clean.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["姓名", "姓氏", "名", "性别", "来源"])
    w.writerows((name, s, given, g, src) for (s, given, g, src), name in clean_dedup.items())

excluded_dedup = {}
for name, g, reason in excluded:
    excluded_dedup.setdefault((name, g), reason)

with open("剔除名单.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["姓名", "性别", "剔除原因"])
    w.writerows((name, g, reason) for (name, g), reason in sorted(excluded_dedup.items()))

cnt = collections.Counter(src for _, _, _, src in clean_dedup)
print(f"清洗后样本: {len(clean_dedup)}  (去重前 {len(clean)})")
for k, v in sorted(cnt.items()):
    print(f"  {k}: {v}")
print("剔除名单: 去重后", len(excluded_dedup), "条 (去重前", len(excluded), "条)")
for k, v in sorted(collections.Counter(excluded_dedup.values()).items()):
    print(f"  {k}: {v}")