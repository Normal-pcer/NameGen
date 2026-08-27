"""验证：把评分中的「姓自身 token」剔除，只看「给定姓后、名的惊讶度(顺口/搭配)」，
再测 姓氏频度 与 评分 的相关性是否消失。
对比 全名平均NLL(旧) vs 仅名部分平均NLL(新)。"""
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from generate_v2_1 import load, score, _step, _predict_pinyin, BOS, EOS  # noqa: E402

MODEL = "name_model_v2_1.pt"
CALIB = "web/assets-pinyin-v2_1/calibration.json"


def score_given_only(model, art, name, gid, s_len):
    """仅对「名部分 + EOS」求平均 NLL，排除姓自身 token 的惊讶度。"""
    char2idx = art["char2idx"]
    pos_max = art["config"]["pos_max"]
    if any(c not in char2idx for c in name):
        return None
    h = None
    cl, sl, tl, h = _step(model, char2idx[BOS], gid, 0, 0, 1.0, 0, h)
    npx, npt = _predict_pinyin(sl, tl)
    total, n = 0.0, 0
    for i, c in enumerate(name):
        cidx = char2idx[c]
        if i >= s_len:  # 只累计名用字（及随后的 EOS 步）
            logp = F.log_softmax(cl, dim=-1)[0, cidx].item()
            total += logp
            n += 1
        cl, sl, tl, h = _step(model, cidx, gid, npx, npt, 1.0, min(i + 1, pos_max), h)
        npx, npt = _predict_pinyin(sl, tl)
    eos = char2idx[EOS]
    logp_eos = F.log_softmax(cl, dim=-1)[0, eos].item()
    total += logp_eos
    n += 1
    return -total / n


def matched(model, art, name, s_len, given_only):
    with open(CALIB, encoding="utf-8") as f:
        cal = json.load(f)
    A, B = cal["A"], cal["B"]
    if given_only:
        nm = score_given_only(model, art, name, 0, s_len)
        nf = score_given_only(model, art, name, 1, s_len)
    else:
        nm = score(model, art, name, 0)
        nf = score(model, art, name, 1)
    if nm is None or nf is None:
        return None
    tot_m = -nm * (len(name) + 1)
    tot_f = -nf * (len(name) + 1)
    mx = max(tot_m, tot_f)
    pM = math.exp(tot_m - mx) / (math.exp(tot_m - mx) + math.exp(tot_f - mx))
    matched_avg = tot_m if pM >= 0.5 else tot_f
    avgNll = -matched_avg / (len(name) + 1)
    return max(0, round(A - B * avgNll, 1))


def main():
    model, art = load(MODEL)
    sdist = art["surname_dist"]
    sdict = {s: c for s, c in sdist}
    ranked = sorted(sdist, key=lambda x: -x[1])
    n = len(ranked)
    picks = ranked[:30]
    step = max(1, n // 25)
    picks += ranked[30::step]
    picks = list({(s, c) for s, c in picks})
    givens = ["伟", "静", "娜", "磊", "敏", "婷", "浩", "宇"]

    for label, given_only in [("旧：全名平均NLL", False), ("新：仅名部分NLL", True)]:
        rows = []
        for sur, cnt in picks:
            scs = []
            for g in givens:
                name = sur + g
                if any(c not in art["char2idx"] for c in name):
                    continue
                s_full = matched(model, art, name, len(sur), given_only)
                if s_full is not None:
                    scs.append(s_full)
            if len(scs) >= 3:
                rows.append((sur, cnt, float(np.mean(scs))))
        logcnt = np.log10([r[1] for r in rows])
        sc = np.array([r[2] for r in rows])
        r = float(np.corrcoef(logcnt, sc)[0, 1])
        print(f"[{label}]  Pearson r(log10频度, 评分) = {r:.3f}")
        if given_only:
            print("  同「名=伟」常见 vs 生僻姓：")
            for sur in ["王", "李", "张", "欧阳", "司马", "鲜于", "仉", "逄"]:
                if sur in sdict:
                    nm = matched(model, art, sur + "伟", len(sur), True)
                    if nm is not None:
                        print(f"    {sur}伟: 姓频={sdict[sur]:>7}  评分={nm}")


if __name__ == "__main__":
    main()
