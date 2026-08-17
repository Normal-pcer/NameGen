import argparse
import csv
import math
import os
import random
from collections import Counter
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS, EOS = "<BOS>", "<EOS>"
ARTIFACTS = "name_model.pt"
CHECKPOINT_DIR = "checkpoints"


class NameModel(nn.Module):
    def __init__(self, vocab_size, embed=128, hidden=256, n_genders=2):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, embed, padding_idx=0)
        self.gender_emb = nn.Embedding(n_genders, embed)
        self.gru = nn.GRU(embed * 2, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)
        self.out.weight = self.char_emb.weight

    def forward(self, x, g, lengths):
        e = torch.cat(
            [self.char_emb(x), self.gender_emb(g).unsqueeze(1).expand(-1, x.size(1), -1)],
            dim=-1,
        )
        packed = nn.utils.rnn.pack_padded_sequence(
            e, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        return self.out(h)


def collate(indices, x, y, g):
    xt = [torch.tensor(x[i]) for i in indices]
    yt = [torch.tensor(y[i]) for i in indices]
    lengths = torch.tensor([len(x[i]) for i in indices])
    gt = torch.tensor([g[i] for i in indices])
    return (
        nn.utils.rnn.pad_sequence(xt, batch_first=True, padding_value=0),
        nn.utils.rnn.pad_sequence(yt, batch_first=True, padding_value=0),
        lengths,
        gt,
    )


def load_data(path):
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))[1:]
    surname_dist = Counter(r[1] for r in rows if r[1])
    samples = [(r[2], r[3]) for r in rows]
    return surname_dist, samples


def build_vocab(samples):
    chars = sorted({c for given, _ in samples for c in given})
    char2idx = {BOS: 0, EOS: 1}
    char2idx.update({c: i + 2 for i, c in enumerate(chars)})
    idx2char = {i: c for c, i in char2idx.items()}
    return char2idx, idx2char


def to_tensors(samples, char2idx):
    x, g, y = [], [], []
    for given, gender in samples:
        gi = 1 if gender == "女" else 0
        ids = [char2idx[c] for c in given]
        x.append([char2idx[BOS]] + ids)
        y.append(ids + [char2idx[EOS]])
        g.append(gi)
    return x, y, g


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

    surname_dist, samples = load_data(args.data)
    char2idx, idx2char = build_vocab(samples)
    x, y, g = to_tensors(samples, char2idx)
    n = len(samples)
    rng = random.Random(args.seed)
    idx = list(range(n))
    rng.shuffle(idx)
    n_val = max(1, n // 20)
    val_idx, train_idx = set(idx[:n_val]), idx[n_val:]
    gender_of = g
    n_female_train = sum(1 for i in train_idx if g[i] == 1)

    model = NameModel(len(char2idx), args.embed, args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def loss_of(indices):
        model.eval()
        total, cnt = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(indices), 1024):
                chunk = indices[s : s + 1024]
                xt, yt, lengths, gt = collate(chunk, x, y, g)
                logits = model(xt, gt, lengths).transpose(1, 2)
                total += F.cross_entropy(
                    logits, yt, reduction="sum", ignore_index=0
                ).item()
                cnt += (yt != 0).sum().item()
        return total / cnt

    print(f"samples={n}  train={len(train_idx)}  val={len(val_idx)}  "
          f"vocab={len(char2idx)}  params={sum(p.numel() for p in model.parameters())}", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        total, cnt = 0.0, 0
        pool = balanced_epoch(train_idx, gender_of, n_female_train, rng)
        for s in range(0, len(pool), args.batch):
            batch = pool[s : s + args.batch]
            xt, yt, lengths, gt = collate(batch, x, y, g)
            logits = model(xt, gt, lengths).transpose(1, 2)
            loss = F.cross_entropy(logits, yt, ignore_index=0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * (yt != 0).sum().item()
            cnt += (yt != 0).sum().item()
        vl = loss_of(list(val_idx))
        print(f"epoch {ep:2d}  train={total / cnt:.4f}  val={vl:.4f}  ppl={math.exp(vl):.2f}", flush=True)

    artifact = {
        "state_dict": model.state_dict(),
        "config": {"embed": args.embed, "hidden": args.hidden},
        "char2idx": char2idx,
        "idx2char": idx2char,
        "surname_dist": list(surname_dist.items()),
        "meta": {
            "val_ppl": math.exp(vl),
            "epochs": args.epochs,
            "train_samples": len(train_idx),
            "seed": args.seed,
            "data": os.path.basename(args.data),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    torch.save(artifact, ARTIFACTS)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.save(artifact, os.path.join(CHECKPOINT_DIR, f"name_model_{stamp}_ppl{math.exp(vl):.2f}.pt"))
    print(f"saved -> {ARTIFACTS} (+ checkpoints/name_model_{stamp}_ppl{math.exp(vl):.2f}.pt)")


if __name__ == "__main__":
    main()