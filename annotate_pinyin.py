"""对训练集「名」字段做拼音注音，并统计每个字的主导读音与置信度 d。

- 注音仅在训练时使用一次；不修改任何姓名原文，也不写入 caller 接口。
- 产出 pinyin_map.json: char -> {reading, d, heteronym, n}
  reading: TONE3 风格（如 sheng4），训练时可拆成 音节 + 声调。
  d: 该字在语料所有出现里主导读音的占比（连续置信度，替代二值异读标记）。
- 用法: venv/Scripts/python.exe annotate_pinyin.py
"""
import csv
import json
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

    # 人工注音覆盖：语料统计与姓名真实读音不符时，以母语者语感为准（d 视为确定）。
    # 依据：评审人对低 d 字的逐字判断。
    OVERRIDES = {
        "更": "geng1",   # 倾向 geng1 而非 geng4
        "汗": "han2",    # 多为少数民族名(可汗/思汗=hán)，仅「汗青」为 hàn 例外
        "朝": "zhao1",   # 姓名多读 zhao1(朝阳/王朝)，chao2 为次
        "率": "shuai4",  # 姓名读 shuai4(率真)，lv4 为次
        "葛": "ge3",     # 姓名读 ge3(葛涵)，ge2 为次
        "长": "chang2",  # 姓名多读 chang2(长乐/长城)，zhang3 为次
        "了": "liao3",   # 轻声修正已覆盖，显式保留更稳妥
        # 佛: fo/fu 读音极近，沿用 fo2
        # 翘: qiao2 与语感一致，消去残差
        "翘": "qiao2",
    }
    for ch, rd in OVERRIDES.items():
        if ch in pinyin_map:
            pinyin_map[ch]["reading"] = rd
            pinyin_map[ch]["d"] = 1.0

    json.dump(pinyin_map, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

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
