"""对训练集「名」字段做拼音注音，并统计每个字的主导读音与置信度 d。

- 注音仅在训练时使用一次；不修改任何姓名原文，也不写入 caller 接口。
- 产出 pinyin_map.json: char -> {reading, d, heteronym, n}
  reading: TONE3 风格（如 sheng4），训练时可拆成 音节 + 声调。
  d: 该字在语料所有出现里主导读音的占比（连续置信度，替代二值异读标记）。
- 用法: venv/Scripts/python.exe annotate_pinyin.py
"""
import csv
import json
import re
from collections import Counter, defaultdict

from pypinyin import pinyin, Style

SRC = "clean.csv"
OUT = "pinyin_map.json"


def main():
    rows = list(csv.reader(open(SRC, encoding="utf-8-sig")))[1:]
    names = [r[2] for r in rows if r and r[0] and r[2]]

    # 逐名标注（上下文消歧），按字聚合各读音出现次数
    per_char = defaultdict(Counter)  # char -> Counter(reading)
    annotated_examples = []
    unreadable = Counter()
    total_chars = 0

    for name in names:
        seq = pinyin(name, style=Style.TONE3)  # 每字最佳猜测（列表的列表）
        if len(seq) != len(name):
            continue
        ok = True
        flat = [s[0] for s in seq]
        for ch, rd in zip(name, flat):
            if not rd or rd[0] == ch:  # pypinyin 不认识该字
                unreadable[ch] += 1
                ok = False
                continue
            per_char[ch][rd] += 1
            total_chars += 1
        if ok and len(annotated_examples) < 12:
            annotated_examples.append((name, "".join(s.replace("v", "ü") for s in flat)))

    # 构建读音表
    pinyin_map = {}
    for ch, counter in per_char.items():
        n = sum(counter.values())
        dominant, cnt = counter.most_common(1)[0]
        d = cnt / n
        # 候选数（异读判定）：用单字 heteronym 查询
        cands = pinyin(ch, style=Style.TONE3, heteronym=True)
        heteronym = len(cands[0]) > 1
        pinyin_map[ch] = {
            "reading": dominant,
            "d": round(d, 4),
            "heteronym": heteronym,
            "n": n,
        }

    # 修正：姓名用字几乎都是满声调。若 pypinyin 把主导读音误标成轻声(无数字)，
    # 则优先改用其带调候选并视为确定读音(d=1.0)；纯轻声字(无带调候选)则 d=0 退回无读音。
    def has_tone(rd):
        return any(ch.isdigit() for ch in rd)

    for ch, m in pinyin_map.items():
        if not has_tone(m["reading"]):
            cands = pinyin(ch, style=Style.TONE3, heteronym=True)[0]
            toned = [c for c in cands if has_tone(c)]
            if toned:
                m["reading"] = toned[0]
                m["d"] = 1.0
                m["heteronym"] = len(cands) > 1
            else:
                m["d"] = 0.0  # 纯轻声字，不提供读音

    # 人工覆盖：姓名读音覆盖表（优先于自动注音）。结构 char -> TONE3 读音。
    # 与自动注音分层，便于版本管理与持续修正。
    OVERRIDE = json.load(open("pinyin_override.json", encoding="utf-8"))
    for ch, val in OVERRIDE.items():
        if ch in pinyin_map:
            if isinstance(val, dict):
                pinyin_map[ch]["reading"] = val["reading"]
                pinyin_map[ch]["d"] = val["d"]
            else:
                pinyin_map[ch]["reading"] = val
                pinyin_map[ch]["d"] = 1.0
            pinyin_map[ch]["overridden"] = True

    json.dump(pinyin_map, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # 姓氏用字专门逻辑：姓氏读音独立成表，处理 单shàn/仇qiú 等罕见异读，
    # 与名用字读音按位置分别取用（解决同字姓/名异读冲突）。
    SUR_OVERRIDE = json.load(open("surname_override.json", encoding="utf-8"))
    surnames = sorted({r[1] for r in rows if r and r[1]})
    surname_pinyin = {}
    for sn in surnames:
        seq = []
        for ch in sn:
            if ch in SUR_OVERRIDE:
                rd = SUR_OVERRIDE[ch]; d = 1.0
            elif ch in pinyin_map:
                rd = pinyin_map[ch]["reading"]; d = pinyin_map[ch]["d"]
            else:
                rd = pinyin(ch, style=Style.TONE3)[0][0]; d = 1.0
            mm = re.match(r"^([a-züv]+?)([0-9]?)$", rd)
            if not mm:
                continue
            seq.append({"ch": ch, "syl": mm.group(1),
                        "tone": int(mm.group(2) or 0), "d": d})
        surname_pinyin[sn] = seq
    json.dump(surname_pinyin, open("surname_pinyin.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("姓氏读音表: %d 个姓氏 -> surname_pinyin.json" % len(surname_pinyin))

    # ---- 统计 ----
    chars = list(pinyin_map)
    n_het = sum(1 for c in chars if pinyin_map[c]["heteronym"])
    ds = [pinyin_map[c]["d"] for c in chars]
    band = lambda lo, hi: sum(1 for x in ds if lo <= x < hi)
    print("注音完成 -> %s" % OUT)
    print("名用字去重数: %d   总标注字次: %d" % (len(chars), total_chars))
    print("其中多音字(候选>1): %d (%.1f%%)" % (n_het, 100 * n_het / len(chars)))
    print("置信度 d 分布:")
    print("  d>=0.999 (近乎确定): %d" % band(0.999, 1.01))
    print("  0.90~0.999 (较确定): %d" % band(0.90, 0.999))
    print("  0.70~0.90  (中等歧义): %d" % band(0.70, 0.90))
    print("  <0.70     (高度歧义): %d" % band(0.0, 0.70))
    print("\n样例注音（名 -> 拼音）:")
    for nm, py in annotated_examples:
        print("  %s -> %s" % (nm, py))
    print("\n重点字主导读音 / d:")
    for ch in ["胜", "重", "行", "长", "乐", "朝", "单", "仇", "涵", "轩", "子", "伟"]:
        if ch in pinyin_map:
            m = pinyin_map[ch]
            print("  %s -> %s  d=%.3f  异读=%s  (出现%d次)" %
                  (ch, m["reading"], m["d"], m["heteronym"], m["n"]))
        else:
            print("  %s -> (语料未出现)" % ch)
    if unreadable:
        print("\npypinyin 无法识别的字(退回无读音/C行为): %s" %
              ",".join(sorted(unreadable)[:20]))
    print("\n低置信度字 (d<0.90，模型会更依赖字形):")
    for ch in sorted(chars, key=lambda c: pinyin_map[c]["d"])[:15]:
        m = pinyin_map[ch]
        if m["d"] < 0.90:
            print("  %s -> %s  d=%.3f 异读=%s" % (ch, m["reading"], m["d"], m["heteronym"]))


if __name__ == "__main__":
    main()
