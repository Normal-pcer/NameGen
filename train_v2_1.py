"""v2.1 训练：修复 v2「推理期拼音清零」的致命缺陷，并加强清洗/去重与性别平衡。

设计要点（详见与用户的讨论）：
  - 在全名(姓名)上训练，模型学到「姓→名」跨边界的音韵规律；
  - 拼音在训练期通过辅头(音节/声调)被「教」进权重；推理期由模型自预测拼音、零查表；
  - 评分与生成共用同一模型，拼音上下文由模型自身产出（无规则表、无外部字典）；
  - 性别 1:1 过采样保持平衡。

产物 name_model_v2_1.pt（不覆盖 v2 的 name_model_pinyin.pt）。
用法: venv/Scripts/python.exe train_v2_1.py [--epochs 25]
"""
import argparse
import csv
import json
import math
import os
import random
import re
from collections import Counter
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from pypinyin import pinyin, Style

from genname.model import PinyinNameModel, BOS, EOS

ARTIFACT = "name_model_v2_1.pt"
CHECKPOINT_DIR = "checkpoints"

CHANNEL_DROPOUT = 0.15   # 训练期把拼音输入通道置零的概率（仅用于鲁棒，推理期不置零）
AUX_WEIGHT = 0.3         # 辅助（音节+声调）损失相对主损失的权重（保持字形为主）
EOS_WEIGHT = 1.0         # 主损失中对停止符 EOS 的加权（1.0=中性，避免过早停笔产生过多单字名）
POS_DIM = 24
POS_MAX = 6              # 名用字位置上限（封顶）

tone_re = re.compile(r"(\d)$")


def split_reading(rd):
    m = tone_re.search(rd)
    if m:
        return rd[: m.start()], int(m.group(1))
    return rd, 0


def load_data(path):
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))[1:]
    surname_dist = Counter()
    samples = []
    for r in rows:
        if not r or len(r) < 4:
            continue
        name, surname, given, gender = r[0], r[1], r[2], r[3]
        if not name or gender not in ("男", "女"):
            continue
        samples.append((name, gender))
        surname_dist[surname] += 1
    return list(surname_dist.items()), samples


def build_vocab(samples):
    chars = sorted({c for name, _ in samples for c in name})
    char2idx = {BOS: 0, EOS: 1}
    char2idx.update({c: i + 2 for i, c in enumerate(chars)})
    idx2char = {i: c for c, i in char2idx.items()}
    return char2idx, idx2char


def build_surname_phonetic(surname_dist, pinyin_map, surname_override):
    chars = sorted({c for s, _ in surname_dist for c in s})
    sp = {}
    for c in chars:
        if c in surname_override:
            sy, tn = split_reading(surname_override[c])
            sp[c] = (sy, tn, 1.0)
        elif c in pinyin_map:
            sy, tn = split_reading(pinyin_map[c]["reading"])
            sp[c] = (sy, tn, 1.0)
        else:
            rd = pinyin(c, style=Style.TONE3)[0][0]
            sy, tn = split_reading(rd)
            sp[c] = (sy, tn, 1.0)
    return sp


def build_phonetic(pinyin_map, surname_phonetic):
    sylls = set()
    for v in pinyin_map.values():
        sy, _ = split_reading(v["reading"])
        sylls.add(sy)
    for sy, _, _ in surname_phonetic.values():
        sylls.add(sy)
    syllable2idx = {s: i + 1 for i, s in enumerate(sorted(sylls))}
    return syllable2idx, 1 + len(sylls)


def to_tensors(samples, char2idx, syllable2idx, pinyin_map, surname_phonetic):
    x, y, px, pt, pd, g, gp = [], [], [], [], [], [], []
    for name, gender in samples:
        gi = 1 if gender == "女" else 0
        ids = [char2idx[c] for c in name]
        x.append([char2idx[BOS]] + ids)
        y.append(ids + [char2idx[EOS]])
        row_px, row_pt, row_pd, row_gp = [0], [0], [0.0], [0]
        for i, c in enumerate(name):
            if c in surname_phonetic:
                sy, tn, d = surname_phonetic[c]
                row_px.append(syllable2idx.get(sy, 0))
                row_pt.append(tn)
                row_pd.append(d)
            elif c in pinyin_map:
                sy, tn = split_reading(pinyin_map[c]["reading"])
                row_px.append(syllable2idx.get(sy, 0))
                row_pt.append(tn)
                row_pd.append(pinyin_map[c]["d"])
            else:
                rd = pinyin(c, style=Style.TONE3)[0][0]
                sy, tn = split_reading(rd)
                row_px.append(syllable2idx.get(sy, 0))
                row_pt.append(tn)
                row_pd.append(1.0)
            row_gp.append(min(i + 1, POS_MAX))
        px.append(row_px)
        pt.append(row_pt)
        pd.append(row_pd)
        gp.append(row_gp)
        g.append(gi)
    return x, y, px, pt, pd, g, gp


def collate(indices, x, y, px, pt, pd, g, gp):
    xt = [torch.tensor(x[i]) for i in indices]
    yt = [torch.tensor(y[i]) for i in indices]
    pxt = [torch.tensor(px[i]) for i in indices]
    ptt = [torch.tensor(pt[i]) for i in indices]
    pdt = [torch.tensor(pd[i], dtype=torch.float) for i in indices]
    gpt = [torch.tensor(gp[i], dtype=torch.long) for i in indices]
    lengths = torch.tensor([len(x[i]) for i in indices])
    gt = torch.tensor([g[i] for i in indices])
    return (
        nn.utils.rnn.pad_sequence(xt, batch_first=True, padding_value=0),
        nn.utils.rnn.pad_sequence(yt, batch_first=True, padding_value=0),
        nn.utils.rnn.pad_sequence(pxt, batch_first=True, padding_value=0),
        nn.utils.rnn.pad_sequence(ptt, batch_first=True, padding_value=0),
        nn.utils.rnn.pad_sequence(pdt, batch_first=True, padding_value=0),
        lengths,
        gt,
        nn.utils.rnn.pad_sequence(gpt, batch_first=True, padding_value=0),
    )


def balanced_epoch(train_idx, gender_of, n_female, rng):
    female = [i for i in train_idx if gender_of[i] == 1]
    male = [i for i in train_idx if gender_of[i] == 0]
    pool = female + rng.choices(male, k=n_female)
    rng.shuffle(pool)
    return pool


@torch.no_grad()
def aux_metrics(model, xt, yt, pxt, ptt, pdt, lengths, gt, gpt):
    model.eval()
    cl, sl, tl = model(xt, gt, pxt, ptt, pdt, lengths, gpt)
    syl_tgt = pxt[:, 1:]
    tone_tgt = ptt[:, 1:]
    mask = (syl_tgt != 0)
    sp = sl[:, :-1].argmax(-1)
    tp = tl[:, :-1].argmax(-1)
    syl_acc = (sp[mask] == syl_tgt[mask]).float().mean().item()
    tone_acc = (tp[mask] == tone_tgt[mask]).float().mean().item()
    return syl_acc, tone_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clean_v2_1.csv")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pinyin_map = json.load(open("pinyin_map.json", encoding="utf-8"))
    surname_override = json.load(open("surname_override.json", encoding="utf-8"))
    surname_dist, samples = load_data(args.data)
    char2idx, idx2char = build_vocab(samples)
    surname_phonetic = build_surname_phonetic(surname_dist, pinyin_map, surname_override)
    syllable2idx, n_syl = build_phonetic(pinyin_map, surname_phonetic)
    n_tone = 5
    x, y, px, pt, pd, g, gp = to_tensors(
        samples, char2idx, syllable2idx, pinyin_map, surname_phonetic
    )
    n = len(samples)
    rng = random.Random(args.seed)
    idx = list(range(n))
    rng.shuffle(idx)
    n_val = max(1, n // 20)
    val_idx, train_idx = set(idx[:n_val]), idx[n_val:]
    gender_of = g
    n_female_train = sum(1 for i in train_idx if g[i] == 1)

    eos_weight = torch.ones(len(char2idx))
    eos_weight[char2idx[EOS]] = EOS_WEIGHT

    model = PinyinNameModel(
        len(char2idx), n_syl, n_tone,
        embed=args.embed, syl_embed=64, tone_embed=16, hidden=args.hidden,
        pos_dim=POS_DIM, pos_max=POS_MAX, channel_dropout=CHANNEL_DROPOUT,
    )
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def loss_of(indices):
        model.eval()
        total, cnt = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(indices), 1024):
                chunk = indices[s: s + 1024]
                xt, yt, pxt, ptt, pdt, lengths, gt, gpt = collate(chunk, x, y, px, pt, pd, g, gp)
                logits, _, _ = model(xt, gt, pxt, ptt, pdt, lengths, gpt)
                total += F.cross_entropy(
                    logits.transpose(1, 2), yt, reduction="sum", ignore_index=0
                ).item()
                cnt += (yt != 0).sum().item()
        return total / cnt

    print("samples=%d train=%d val=%d vocab=%d n_syl=%d params=%s" % (
        n, len(train_idx), len(val_idx), len(char2idx), n_syl,
        sum(p.numel() for p in model.parameters())))
    for ep in range(1, args.epochs + 1):
        model.train()
        total, aux_total, cnt = 0.0, 0.0, 0
        pool = balanced_epoch(train_idx, gender_of, n_female_train, rng)
        for s in range(0, len(pool), args.batch):
            batch = pool[s: s + args.batch]
            xt, yt, pxt, ptt, pdt, lengths, gt, gpt = collate(batch, x, y, px, pt, pd, g, gp)
            cl, sl, tl = model(xt, gt, pxt, ptt, pdt, lengths, gpt)
            char_loss = F.cross_entropy(
                cl.transpose(1, 2), yt, ignore_index=0, weight=eos_weight
            )
            syl_tgt = pxt[:, 1:]
            tone_tgt = ptt[:, 1:]
            d_tgt = pdt[:, 1:]
            mask = (syl_tgt != 0).float()
            syl_ce = F.cross_entropy(sl[:, :-1].transpose(1, 2), syl_tgt,
                                     reduction="none", ignore_index=0)
            tone_ce = F.cross_entropy(tl[:, :-1].transpose(1, 2), tone_tgt,
                                      reduction="none", ignore_index=0)
            aux = ((syl_ce + tone_ce) * mask * d_tgt).sum() / (mask.sum() + 1e-8)
            loss = char_loss + AUX_WEIGHT * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += char_loss.item() * (yt != 0).sum().item()
            aux_total += aux.item() * (yt != 0).sum().item()
            cnt += (yt != 0).sum().item()
        vl = loss_of(list(val_idx))
        sv, tv = aux_metrics(model, *collate(list(val_idx), x, y, px, pt, pd, g, gp))
        print("epoch %2d train=%.4f aux=%.4f val=%.4f ppl=%.2f syl_acc=%.3f tone_acc=%.3f"
              % (ep, total / cnt, aux_total / cnt, vl, math.exp(vl), sv, tv), flush=True)

    artifact = {
        "state_dict": model.state_dict(),
        "config": {"embed": args.embed, "hidden": args.hidden,
                   "syl_embed": 64, "tone_embed": 16, "n_syl": n_syl, "n_tone": n_tone,
                   "pos_dim": POS_DIM, "pos_max": POS_MAX},
        "char2idx": char2idx,
        "idx2char": idx2char,
        "surname_dist": surname_dist,
        "phonetic": {
            "syllable2idx": syllable2idx,
            "pinyin_map": pinyin_map,
            "surname_phonetic": {c: {"syl": s, "tone": t, "d": d}
                                 for c, (s, t, d) in surname_phonetic.items()},
        },
        "meta": {
            "val_ppl": math.exp(vl), "epochs": args.epochs,
            "train_samples": len(train_idx), "seed": args.seed,
            "data": os.path.basename(args.data),
            "kind": "pinyin-fullname-internalized-v2_1",
            "inference": "self-predicted pinyin (no external dict); px/pt fed from model's own syl/tone heads",
            "channel_dropout": CHANNEL_DROPOUT, "aux_weight": AUX_WEIGHT,
            "eos_weight": EOS_WEIGHT, "pos_dim": POS_DIM, "pos_max": POS_MAX,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    torch.save(artifact, ARTIFACT)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.save(artifact, os.path.join(CHECKPOINT_DIR, f"name_model_v2_1_{stamp}_ppl{math.exp(vl):.2f}.pt"))
    print("saved -> %s (+ checkpoints/name_model_v2_1_%s.pt)" % (ARTIFACT, stamp))


if __name__ == "__main__":
    main()
