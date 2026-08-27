"""拼音增强版训练：把「姓+名」作为完整序列训练，模型额外条件于
(字, 音节, 声调, 性别)，并用连续置信度 d 对拼音通道做信任门控。
- 注音来源: pinyin_map.json（annotate_pinyin.py 产出，已含人工覆盖）
- 生成: 按真实频次采样姓氏作首 token，模型自回归续写名
- 打分: 参考全名（见 export_score_calibration 的对应改写）
- 输出: name_model_pinyin.pt（绝不覆盖 v1 的 name_model.pt）
用法: venv/Scripts/python.exe train_pinyin_model.py [--epochs 20]
"""
import argparse
import csv
import json
import math
import os
import random
import re
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS, EOS = "<BOS>", "<EOS>"
ARTIFACT = "name_model_pinyin.pt"
CHECKPOINT_DIR = "checkpoints"

tone_re = re.compile(r"(\d)$")


def split_reading(rd):
    m = tone_re.search(rd)
    if m:
        return rd[: m.start()], int(m.group(1))
    return rd, 0


class PinyinNameModel(nn.Module):
    def __init__(self, vocab_size, n_syl, n_tone, embed=128, syl_embed=64,
                 tone_embed=16, hidden=128, n_genders=2):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, embed, padding_idx=0)
        self.syl_emb = nn.Embedding(n_syl, syl_embed, padding_idx=0)
        self.tone_emb = nn.Embedding(n_tone, tone_embed, padding_idx=0)
        self.gender_emb = nn.Embedding(n_genders, embed)
        self.gru = nn.GRU(embed + syl_embed + tone_embed + embed, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)
        self.out.weight = self.char_emb.weight

    def _embed(self, x, px, pt, pd, g):
        ce = self.char_emb(x)
        pd_e = pd.unsqueeze(-1)
        se = self.syl_emb(px) * pd_e
        te = self.tone_emb(pt) * pd_e
        ge = self.gender_emb(g).unsqueeze(1).expand(-1, x.size(1), -1)
        return torch.cat([ce, se, te, ge], dim=-1)

    def forward(self, x, g, px, pt, pd, lengths):
        e = self._embed(x, px, pt, pd, g)
        packed = nn.utils.rnn.pack_padded_sequence(
            e, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        return self.out(h)

    def step(self, x, g, px, pt, pd, h):
        e = self._embed(x, px, pt, pd, g)
        h, _ = self.gru(e, h)
        return self.out(h[:, -1]), h


def load_data(path):
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))[1:]
    surname_dist = []
    seen = set()
    for r in rows:
        if not r or not r[0]:
            continue
        s = r[1]
        if s not in seen:
            seen.add(s)
            surname_dist.append((s, 0))
        idx = [i for i, (ss, _) in enumerate(surname_dist) if ss == s][0]
        surname_dist[idx] = (s, surname_dist[idx][1] + 1)
    samples = [(r[0], r[3]) for r in rows if r and r[0] and r[3] in ("男", "女")]
    return surname_dist, samples


def build_vocab(samples):
    chars = sorted({c for name, _ in samples for c in name})
    char2idx = {BOS: 0, EOS: 1}
    char2idx.update({c: i + 2 for i, c in enumerate(chars)})
    idx2char = {i: c for c, i in char2idx.items()}
    return char2idx, idx2char


def build_phonetic(pinyin_map):
    sylls = set()
    for v in pinyin_map.values():
        sy, _ = split_reading(v["reading"])
        sylls.add(sy)
    syllable2idx = {s: i + 1 for i, s in enumerate(sorted(sylls))}  # 0=未知
    return syllable2idx, 1 + len(sylls)  # n_syl (含 0)


def to_tensors(samples, char2idx, syllable2idx, pinyin_map):
    x, y, px, pt, pd, g = [], [], [], [], [], []
    for name, gender in samples:
        gi = 1 if gender == "女" else 0
        ids = [char2idx[c] for c in name]
        x.append([char2idx[BOS]] + ids)
        y.append(ids + [char2idx[EOS]])
        # 拼音对齐：BOS 位置无拼音(0)；其余取该字注音
        row_px, row_pt, row_pd = [0], [0], [0.0]
        for c in name:
            if c in pinyin_map:
                sy, tn = split_reading(pinyin_map[c]["reading"])
                row_px.append(syllable2idx.get(sy, 0))
                row_pt.append(tn)
                row_pd.append(pinyin_map[c]["d"])
            else:
                row_px.append(0)
                row_pt.append(0)
                row_pd.append(0.0)
        px.append(row_px)
        pt.append(row_pt)
        pd.append(row_pd)
        g.append(gi)
    return x, y, px, pt, pd, g


def collate(indices, x, y, px, pt, pd, g):
    xt = [torch.tensor(x[i]) for i in indices]
    yt = [torch.tensor(y[i]) for i in indices]
    pxt = [torch.tensor(px[i]) for i in indices]
    ptt = [torch.tensor(pt[i]) for i in indices]
    pdt = [torch.tensor(pd[i], dtype=torch.float) for i in indices]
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
    )


def balanced_epoch(train_idx, gender_of, n_female, rng):
    female = [i for i in train_idx if gender_of[i] == 1]
    male = [i for i in train_idx if gender_of[i] == 0]
    pool = female + rng.choices(male, k=n_female)
    rng.shuffle(pool)
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clean.csv")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pinyin_map = json.load(open("pinyin_map.json", encoding="utf-8"))
    surname_dist, samples = load_data(args.data)
    char2idx, idx2char = build_vocab(samples)
    syllable2idx, n_syl = build_phonetic(pinyin_map)
    n_tone = 5  # 1-4 + 0(未知/轻声)
    x, y, px, pt, pd, g = to_tensors(samples, char2idx, syllable2idx, pinyin_map)
    n = len(samples)
    rng = random.Random(args.seed)
    idx = list(range(n))
    rng.shuffle(idx)
    n_val = max(1, n // 20)
    val_idx, train_idx = set(idx[:n_val]), idx[n_val:]
    gender_of = g
    n_female_train = sum(1 for i in train_idx if g[i] == 1)

    model = PinyinNameModel(
        len(char2idx), n_syl, n_tone,
        embed=args.embed, syl_embed=64, tone_embed=16, hidden=args.hidden,
    )
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def loss_of(indices):
        model.eval()
        total, cnt = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(indices), 1024):
                chunk = indices[s: s + 1024]
                xt, yt, pxt, ptt, pdt, lengths, gt = collate(chunk, x, y, px, pt, pd, g)
                logits = model(xt, gt, pxt, ptt, pdt, lengths).transpose(1, 2)
                total += F.cross_entropy(logits, yt, reduction="sum", ignore_index=0).item()
                cnt += (yt != 0).sum().item()
        return total / cnt

    print("samples=%d train=%d val=%d vocab=%d n_syl=%d params=%s" % (
        n, len(train_idx), len(val_idx), len(char2idx), n_syl,
        sum(p.numel() for p in model.parameters())))
    for ep in range(1, args.epochs + 1):
        model.train()
        total, cnt = 0.0, 0
        pool = balanced_epoch(train_idx, gender_of, n_female_train, rng)
        for s in range(0, len(pool), args.batch):
            batch = pool[s: s + args.batch]
            xt, yt, pxt, ptt, pdt, lengths, gt = collate(batch, x, y, px, pt, pd, g)
            logits = model(xt, gt, pxt, ptt, pdt, lengths).transpose(1, 2)
            loss = F.cross_entropy(logits, yt, ignore_index=0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * (yt != 0).sum().item()
            cnt += (yt != 0).sum().item()
        vl = loss_of(list(val_idx))
        print("epoch %2d train=%.4f val=%.4f ppl=%.2f" % (ep, total / cnt, vl, math.exp(vl)), flush=True)

    artifact = {
        "state_dict": model.state_dict(),
        "config": {"embed": args.embed, "hidden": args.hidden,
                   "syi_embed": 64, "tone_embed": 16, "n_syl": n_syl, "n_tone": n_tone},
        "char2idx": char2idx,
        "idx2char": idx2char,
        "surname_dist": surname_dist,
        "phonetic": {
            "syllable2idx": syllable2idx,
            "pinyin_map": pinyin_map,
        },
        "meta": {
            "val_ppl": math.exp(vl), "epochs": args.epochs,
            "train_samples": len(train_idx), "seed": args.seed,
            "data": os.path.basename(args.data),
            "kind": "pinyin-fullname",
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    torch.save(artifact, ARTIFACT)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.save(artifact, os.path.join(CHECKPOINT_DIR, f"name_model_pinyin_{stamp}_ppl{math.exp(vl):.2f}.pt"))
    print("saved -> %s (+ checkpoints/name_model_pinyin_%s.pt)" % (ARTIFACT, stamp))


if __name__ == "__main__":
    main()
