"""为网页版「名字流行度打分」导出校准参数。

做法：
  1. 用 GRU 对 clean.csv 全量行计算 名字部分 的平均负对数似然（含 EOS，
     教师强制，按 (长度+1) 归一化）。姓氏不参与分析。
     校准集合为全量行：同名不同姓是不同的人，其重复出现正是流行度证据。
  2. 拟合线性映射 score = A - B * avgNLL：
     单调（NLL 越低越典型 → 分数越高），并让绝大多数样本落在 0~100。
     分数本身不承载绝对语义，仅保证相对次序正确。
  3. 顺带在语料上评估「性别识别」：P(g|name) ∝ P(name|g)，均匀先验。

产物：web/assets/calibration.json

用法：python export_score_calibration.py [--model name_model.pt] [--csv clean.csv]
"""

import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from genname.model import GENDER_ID, NameModel
from genname.surnames import COMPOUND


@torch.no_grad()
def batch_nll(model, char2idx, samples, batch_size=2048):
    """samples: [(given_str, gid), ...] -> 每条的平均 NLL（含 EOS 步）。"""
    bos, eos = char2idx["<BOS>"], char2idx["<EOS>"]
    order = sorted(range(len(samples)), key=lambda i: len(samples[i][0]))

    out = [None] * len(samples)
    for start in range(0, len(order), batch_size):
        idxs = order[start:start + batch_size]
        seqs = [samples[i][0] for i in idxs]
        maxlen = max(len(s) for s in seqs) + 1
        x = torch.zeros(len(idxs), maxlen + 1, dtype=torch.int64)
        y = torch.zeros(len(idxs), maxlen, dtype=torch.int64)
        lengths = torch.zeros(len(idxs), dtype=torch.int64)
        for r, s in enumerate(seqs):
            x[r, : len(s) + 1] = torch.tensor([bos] + [char2idx[c] for c in s])
            y[r, : len(s) + 1] = torch.tensor([char2idx[c] for c in s] + [eos])
            lengths[r] = len(s) + 1
        g = torch.tensor([samples[i][1] for i in idxs], dtype=torch.int64)

        logits = model(x, g, lengths)  # [B, T, V]
        logp = F.log_softmax(logits, dim=-1)
        step_nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # [B, T]
        mask = torch.arange(maxlen).unsqueeze(0) < lengths.unsqueeze(1)
        nll_sum = (step_nll * mask).sum(1)
        rows = (nll_sum / lengths.float()).numpy()
        for r, i in enumerate(idxs):
            out[i] = float(rows[r])
    return np.array(out)


def fit_linear(nll):
    """score = A - B*nll，使 NLL 的 p02 -> 95 分、p98 -> 5 分。"""
    lo, hi = np.quantile(nll, [0.02, 0.98])
    b = 90.0 / (hi - lo)
    a = 95.0 + b * lo
    return round(float(a), 4), round(float(b), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="name_model.pt")
    parser.add_argument("--csv", default="clean.csv")
    parser.add_argument(
        "--out",
        default=None,
        help="输出目录（默认 web/assets；自定义语料可用 web/assets-xxx 配合 ?assets=xxx）",
    )
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out or os.path.join(root, "web", "assets")
    os.makedirs(out_dir, exist_ok=True)
    art = torch.load(args.model, weights_only=False, map_location="cpu")
    cfg = art["config"]
    model = NameModel(len(art["char2idx"]), **cfg)
    model.load_state_dict(art["state_dict"])
    model.eval()
    char2idx = art["char2idx"]

    rows = list(csv.reader(open(args.csv, encoding="utf-8-sig")))[1:]
    samples = [(r[2], GENDER_ID[r[3]]) for r in rows if r and r[0]]
    skipped = sum(
        1 for given, _ in samples if any(c not in char2idx for c in given)
    )
    samples = [(s, g) for s, g in samples if all(c in char2idx for c in s)]
    print(f"样本 {len(samples)} 行（跳过含未收录字符 {skipped} 行）")

    nll_true = batch_nll(model, char2idx, samples)

    # ---- 线性映射校准 ----
    a, b = fit_linear(nll_true)
    scores = a - b * nll_true
    pct_in_range = float(np.mean((scores >= 0) & (scores <= 100)))
    print(f"\n映射: score = {a} - {b} * avgNLL")
    print(f"落在 [0,100] 的比例: {pct_in_range:.1%}")
    print("分位数对照:")
    for q in (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99):
        v = float(np.quantile(nll_true, q))
        print(f"  NLL p{q * 100:4.1f} = {v:.3f} -> score {a - b * v:6.1f}")

    # ---- 性别识别评估（语料内自评，偏乐观）----
    # 同一名字在两性别下的总似然之比与平均 NLL 之比较等价（长度相同），
    # 故直接比较 avgNLL 即得 P(g|name) 的 argmax。
    nll_as_male = batch_nll(model, char2idx, [(s, 0) for s, _ in samples])
    nll_as_female = batch_nll(model, char2idx, [(s, 1) for s, _ in samples])
    is_male = np.array([g == 0 for _, g in samples])
    acc = float(np.mean((nll_as_male <= nll_as_female) == is_male))
    print(f"\n性别识别准确率（语料内自评，偏乐观）: {acc:.1%}")

    payload = {
        "A": a,
        "B": b,
        "includeEos": True,
        "calibratedOn": len(samples),
        "pctInRange": round(pct_in_range, 4),
        "genderAccuracyInSample": round(acc, 4),
        "compoundSurnames": COMPOUND,
    }
    out_path = os.path.join(out_dir, "calibration.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"\n已写入 {os.path.relpath(out_path, root)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
