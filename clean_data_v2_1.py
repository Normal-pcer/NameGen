"""v2.1 数据清洗：在 raw.csv 上去重 + 清洗，产出 clean_v2_1.csv。

清洗规则：
  - 丢弃 性别 非 男/女（即「未知」）的行；
  - 仅保留「纯汉字、长度 2~4」的全名；
  - 按 (姓名, 性别) 去重，避免高频名被过度拟合、也避免音韵规律被淹没；
  - 姓氏分布单独统计（用于后续按样本分布随机采样姓氏作首 token）。

输出列：姓名, 姓氏, 名, 性别, 来源
（与旧 clean.csv 结构兼容，但本脚本写 clean_v2_1.csv，不覆盖旧产物。）
"""
import csv
import re
import collections

from genname.surnames import COMPOUND

CJK = re.compile(r"^[\u4e00-\u9fff]+$")


def main():
    rows = [r for r in csv.reader(open("raw.csv", encoding="utf-8-sig"))][1:]
    parsed = []
    for row in rows:
        if len(row) < 3:
            continue
        parsed.append((row[0].strip(), row[1], row[2].strip()))
    rows = parsed

    clean, excluded = [], []
    for name, prov, g in rows:
        if g not in ("男", "女"):
            excluded.append((name, g, "性别未知/非法"))
            continue
        if not CJK.match(name):
            excluded.append((name, g, "含非汉字字符"))
            continue
        if not (2 <= len(name) <= 4):
            excluded.append((name, g, "长度不在2-4"))
            continue
        cs = next((s for s in COMPOUND if name.startswith(s)), None)
        if cs is not None:
            surname, given = cs, name[len(cs):]
            src = f"复姓{len(name)}字"
        else:
            surname, given = name[0], name[1:]
            src = f"单姓{len(name)}字"
        clean.append((name, surname, given, g, src))

    clean_dedup = {}
    for row in clean:
        clean_dedup.setdefault((row[0], row[3]), row)  # 按 (姓名, 性别) 去重

    with open("clean_v2_1.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["姓名", "姓氏", "名", "性别", "来源"])
        w.writerows(clean_dedup.values())

    excluded_dedup = {}
    for name, g, reason in excluded:
        excluded_dedup.setdefault((name, g), reason)

    cnt = collections.Counter(r[4] for r in clean_dedup.values())
    gc = collections.Counter(r[3] for r in clean_dedup.values())
    print(f"清洗后样本: {len(clean_dedup)}  (去重前 {len(clean)})")
    for k, v in sorted(cnt.items()):
        print(f"  {k}: {v}")
    print(f"性别分布: " + "  ".join(f"{k}={v}" for k, v in gc.most_common()))
    print(f"剔除: 去重后 {len(excluded_dedup)} 条")
    for k, v in sorted(collections.Counter(excluded_dedup.values()).items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
