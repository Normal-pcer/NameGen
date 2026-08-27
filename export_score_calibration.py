"""为网页版「名字流行度打分」导出校准参数。

v1（默认 / --kind v1）：
  对 名字部分 计算平均 NLL（姓氏不参与），线性映射到 0~100。
拼音版（--kind pinyin）：
  对 带姓氏的全名 计算平均 NLL（table-free：拼音通道全 0，gp 按名用字位置），
  同样线性映射到 0~100；更符合「含姓氏全名」的评估意图。

产物：web/assets/calibration.json 或 web/assets-pinyin/calibration.json

用法：
  python export_score_calibration.py --kind v1
  python export_score_calibration.py --kind pinyin --model name_model_pinyin.pt \
         --out web/assets-pinyin
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from genname.model import GENDER_ID, NameModel, PinyinNameModel, BOS, EOS
from genname.surnames import COMPOUND


@torch.no_grad()
def batch_nll(model, char2idx, samples, batch_size=2048):
    """samples: [(given_str, gid), ...] -> 每条的平均 NLL（含 EOS 步，仅名）。"""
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

        logits = model(x, g, lengths)
        logp = F.log_softmax(logits, dim=-1)
        step_nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        mask = torch.arange(maxlen).unsqueeze(0) < lengths.unsqueeze(1)
        nll_sum = (step_nll * mask).sum(1)
        rows = (nll_sum / lengths.float()).numpy()
        for r, i in enumerate(idxs):
            out[i] = float(rows[r])
    return np.array(out)


@torch.no_grad()
def batch_nll_pinyin(model, char2idx, samples, pos_max=5, batch_size=2048):
    """samples: [(fullname, surname, gid), ...] -> 每条全名的平均 NLL（含 EOS 步）。
    table-free：拼音通道全 0；gp 按名用字位置（姓字=0，第 k 名用字=k）。
    """
    bos, eos = char2idx[BOS], char2idx[EOS]
    order = sorted(range(len(samples)), key=lambda i: len(samples[i][0]))
    out = [None] * len(samples)
    for start in range(0, len(order), batch_size):
        idxs = order[start:start + batch_size]
        seqs = [samples[i][0] for i in idxs]
        surs = [samples[i][1] for i in idxs]
        maxlen = max(len(s) for s in seqs) + 1
        B = len(idxs)
        x = torch.zeros(B, maxlen + 1, dtype=torch.int64)
        y = torch.zeros(B, maxlen, dtype=torch.int64)
        px = torch.zeros(B, maxlen + 1, dtype=torch.int64)
        pt = torch.zeros(B, maxlen + 1, dtype=torch.int64)
        pd = torch.zeros(B, maxlen + 1)
        gp = torch.zeros(B, maxlen + 1, dtype=torch.int64)
        lengths = torch.zeros(B, dtype=torch.int64)
        for r, s in enumerate(seqs):
            s_len = len(surs[r])
            ids = [char2idx[c] for c in s]
            x[r, : len(s) + 1] = torch.tensor([bos] + ids)
            y[r, : len(s) + 1] = torch.tensor(ids + [eos])
            for i, _c in enumerate(s):
                gp[r, i + 1] = 0 if i < s_len else min(i - s_len + 1, pos_max)
            lengths[r] = len(s) + 1
        g = torch.tensor([samples[i][2] for i in idxs], dtype=torch.int64)
        logits = model(x, g, px, pt, pd, lengths, gp)[0]
        logp = F.log_softmax(logits, dim=-1)
        step_nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        mask = torch.arange(maxlen).unsqueeze(0) < lengths.unsqueeze(1)
        nll_sum = (step_nll * mask).sum(1)
        rows = (nll_sum / lengths.float()).numpy()
        for r, i in enumerate(idxs):
            out[i] = float(rows[r])
    return np.array(out)


@torch.no_grad()
def batch_nll_pinyin_self(model, char2idx, samples, pos_max=6, force_gid=None):
    """v2.1：对『带姓氏全名』算平均 NLL，拼音上下文由模型自预测（零查表）。
    与 generate_v2_1.score 完全一致（逐样本 batch=1 调用，规避 step 的批维限制）；
    用于校准打分参数。"""
    bos, eos = char2idx[BOS], char2idx[EOS]
    out = []
    for fn, sur, gid in samples:
        if force_gid is not None:
            gid = force_gid
        ids = [char2idx[c] for c in fn]
        s_len = len(sur)
        g = torch.tensor([gid], dtype=torch.int64)
        cl, sl, tl, h = model.step(
            torch.tensor([[bos]], dtype=torch.int64), g,
            torch.zeros(1, 1, dtype=torch.int64), torch.zeros(1, 1, dtype=torch.int64),
            torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int64), None)
        npx = int(sl.argmax(-1).item())
        npt = int(tl.argmax(-1).item())
        tot = 0.0
        n = 0
        for i, cidx in enumerate(ids):
            if i >= s_len:  # 仅名用字（及 EOS 步）计入惊讶度，排除姓自身 token
                lp = float(F.log_softmax(cl[0], dim=-1)[cidx])
                tot += lp
                n += 1
            gpv = min(i + 1, pos_max)
            cl, sl, tl, h = model.step(
                torch.tensor([[cidx]], dtype=torch.int64), g,
                torch.tensor([[npx]], dtype=torch.int64),
                torch.tensor([[npt]], dtype=torch.int64),
                torch.ones(1, 1), torch.tensor([[gpv]], dtype=torch.int64), h)
            npx = int(sl.argmax(-1).item())
            npt = int(tl.argmax(-1).item())
        lp_eos = float(F.log_softmax(cl[0], dim=-1)[eos])
        tot += lp_eos
        n += 1
        out.append(-tot / n)
    return np.array(out)


def fit_linear(nll):
    lo, hi = np.quantile(nll, [0.02, 0.98])
    b = 90.0 / (hi - lo)
    a = 95.0 + b * lo
    return round(float(a), 4), round(float(b), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="name_model.pt")
    parser.add_argument("--csv", default="clean.csv")
    parser.add_argument("--out", default=None)
    parser.add_argument("--kind", choices=["v1", "pinyin", "pinyin-v2_1"], default="v1")
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    if args.out:
        out_dir = args.out
    elif args.kind == "pinyin-v2_1":
        out_dir = os.path.join(root, "web", "assets-pinyin-v2_1")
        if args.csv == "clean.csv":
            args.csv = "clean_v2_1.csv"
    elif args.kind == "pinyin":
        out_dir = os.path.join(root, "web", "assets-pinyin")
    else:
        out_dir = os.path.join(root, "web", "assets")
    os.makedirs(out_dir, exist_ok=True)

    art = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg = art["config"]
    is_pinyin = args.kind in ("pinyin", "pinyin-v2_1")
    is_v21 = args.kind == "pinyin-v2_1"
    syl_embed = cfg.get("syl_embed", cfg.get("syi_embed", 64))

    rows = list(csv.reader(open(args.csv, encoding="utf-8-sig")))[1:]
    char2idx = art["char2idx"]

    if is_pinyin:
        model = PinyinNameModel(
            len(char2idx), cfg["n_syl"], cfg["n_tone"],
            embed=cfg["embed"], hidden=cfg["hidden"],
            syl_embed=syl_embed, tone_embed=cfg.get("tone_embed", 16),
            pos_dim=cfg.get("pos_dim", 24), pos_max=cfg.get("pos_max", 5),
            channel_dropout=0.0,
        )
        model.load_state_dict(art["state_dict"])
        model.eval()
        samples = [(r[0], (r[1] if r[1] else r[0][0]), GENDER_ID[r[3]])
                   for r in rows if r and r[0] and r[3] in ("男", "女")]
        skipped = sum(1 for fn, sur, _ in samples if any(c not in char2idx for c in fn))
        samples = [(fn, sur, g) for fn, sur, g in samples if all(c in char2idx for c in fn)]
        if is_v21:
            pos_max = cfg.get("pos_max", 6)
            nll_true = batch_nll_pinyin_self(model, char2idx, samples, pos_max=pos_max)
            nll_as_male = batch_nll_pinyin_self(model, char2idx, [(fn, sur, 0) for fn, sur, _ in samples], pos_max=pos_max)
            nll_as_female = batch_nll_pinyin_self(model, char2idx, [(fn, sur, 1) for fn, sur, _ in samples], pos_max=pos_max)
        else:
            pos_max = cfg.get("pos_max", 5)
            nll_true = batch_nll_pinyin(model, char2idx, samples, pos_max=pos_max)
            nll_as_male = batch_nll_pinyin(model, char2idx, [(fn, sur, 0) for fn, sur, _ in samples], pos_max=pos_max)
            nll_as_female = batch_nll_pinyin(model, char2idx, [(fn, sur, 1) for fn, sur, _ in samples], pos_max=pos_max)
        print("拼音版(%s)：对「带姓氏全名」计算 NLL（%d 行，跳过 %d 含未收录字）" % (args.kind, len(samples), skipped))
    else:
        model = NameModel(len(char2idx), **cfg)
        model.load_state_dict(art["state_dict"])
        model.eval()
        samples = [(r[2], GENDER_ID[r[3]]) for r in rows if r and r[0]]
        skipped = sum(1 for given, _ in samples if any(c not in char2idx for c in given))
        samples = [(s, g) for s, g in samples if all(c in char2idx for c in s)]
        print("v1：对「名字部分」计算 NLL（%d 行，跳过 %d 含未收录字）" % (len(samples), skipped))
        nll_true = batch_nll(model, char2idx, samples)
        nll_as_male = batch_nll(model, char2idx, [(s, 0) for s, _ in samples])
        nll_as_female = batch_nll(model, char2idx, [(s, 1) for s, _ in samples])

    a, b = fit_linear(nll_true)
    scores = a - b * nll_true
    pct_in_range = float(np.mean((scores >= 0) & (scores <= 100)))
    print(f"\n映射: score = {a} - {b} * avgNLL")
    print(f"落在 [0,100] 的比例: {pct_in_range:.1%}")
    print("分位数对照:")
    for q in (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99):
        v = float(np.quantile(nll_true, q))
        print(f"  NLL p{q * 100:4.1f} = {v:.3f} -> score {a - b * v:6.1f}")

    is_male = np.array([g == 0 for _, _, g in samples]) if is_pinyin else np.array([g == 0 for _, g in samples])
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
        "kind": args.kind,
        "scoresFullName": is_pinyin,
    }
    out_path = os.path.join(out_dir, "calibration.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"\n已写入 {os.path.relpath(out_path, root)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
