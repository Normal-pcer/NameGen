import csv
import collections

COMPOUND = [
    "欧阳", "司马", "上官", "诸葛", "东方", "独孤", "南宫", "夏侯", "皇甫", "长孙",
    "慕容", "司徒", "令狐", "尉迟", "公孙", "轩辕", "端木", "呼延", "拓跋", "澹台",
    "百里", "东郭", "南门", "西门", "第五", "公羊", "公冶", "太史", "申屠", "钟离",
    "完颜", "宗政", "濮阳", "单于", "宇文", "闾丘", "颛孙", "巫马", "夹谷", "漆雕",
    "壤驷", "东野", "微生", "羊舌", "段干", "梁丘", "左丘", "东门", "谷梁", "鲜于",
    "万俟", "宰父", "子车", "闻人", "仉督", "司空", "仲孙", "叔孙", "屈突", "东宫",
    "南荣",
]

rows = [r for r in csv.reader(open("raw.csv", encoding="utf-8-sig"))][1:]
rows = [r for r in rows if r[2] in ("男", "女")]

surname_set = set(
    n[0]
    for n, _, g in rows
    if len(n) in (2, 3) and not any(n.startswith(s) for s in COMPOUND)
)

target = [
    r
    for r in rows
    if len(r[0]) == 4 and not any(r[0].startswith(s) for s in COMPOUND)
]

agg = collections.defaultdict(lambda: collections.Counter())
for name, prov, g in target:
    agg[name][g] += 1

out = []
for name, gc in sorted(agg.items()):
    double = name[0] in surname_set and name[1] in surname_set
    out.append(
        {
            "姓名": name,
            "总数": sum(gc.values()),
            "男": gc.get("男", 0),
            "女": gc.get("女", 0),
            "疑似双姓拼接": "是" if double else "",
        }
    )

with open("单姓四字名.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["姓名", "总数", "男", "女", "疑似双姓拼接"])
    w.writeheader()
    w.writerows(out)

n_double = sum(1 for o in out if o["疑似双姓拼接"])
print(f"去重后共 {len(out)} 个单姓四字名，其中疑似父母双姓拼接 {n_double} 个")
print("样本（前 30 个）：")
for o in out[:30]:
    print(f"  {o['姓名']}  男{o['男']}/女{o['女']}  {o['疑似双姓拼接']}")
print(f"完整列表已写入 单姓四字名.csv")