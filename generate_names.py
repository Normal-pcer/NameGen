import argparse
import csv
import random

import torch
import torch.nn.functional as F

from train_name_model import BOS, EOS, NameModel

GENDER_ID = {"男": 0, "女": 1}
GENDER_NAME = {0: "男", 1: "女"}


def load_artifacts(path="name_model.pt"):
    art = torch.load(path, weights_only=False)
    model = NameModel(len(art["char2idx"]), **art["config"])
    model.load_state_dict(art["state_dict"])
    model.eval()
    surnames = [(s, c) for s, c in art["surname_dist"]]
    return model, art["char2idx"], art["idx2char"], surnames


def sample_surname(surnames, rng):
    pairs = [s for s, _ in surnames]
    weights = [c for _, c in surnames]
    return rng.choices(pairs, weights=weights, k=1)[0]


def generate_given(model, char2idx, idx2char, gid, rng, temp=0.9, top_k=20, max_len=3):
    with torch.no_grad():
        h = None
        x = torch.tensor([[char2idx[BOS]]])
        gt = torch.tensor([gid])
        chars = []
        for _ in range(max_len):
            e = torch.cat(
                [model.char_emb(x), model.gender_emb(gt).unsqueeze(1).expand(-1, x.size(1), -1)],
                dim=-1,
            )
            h, _ = model.gru(e, h)
            logits = model.out(h[:, -1]) / temp
            k = min(top_k, logits.size(-1))
            topv, _ = torch.topk(logits, k)
            logits[logits < topv[:, -1].unsqueeze(-1)] = float("-inf")
            probs = F.softmax(logits, dim=-1).squeeze(0)
            idx = torch.multinomial(probs, 1).item()
            ch = idx2char[idx]
            if ch == EOS:
                break
            chars.append(ch)
            x = torch.tensor([[idx]])
    return "".join(chars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="name_model.pt")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--gender", choices=["男", "女"], default="男")
    ap.add_argument("--temp", type=float, default=1.2)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model, char2idx, idx2char, surnames = load_artifacts(args.model)
    rng = random.Random(args.seed)

    train_names = set()
    for r in csv.reader(open("clean.csv", encoding="utf-8-sig")):
        train_names.add(r[0])

    gid = GENDER_ID[args.gender]
    seen = set(train_names)
    names = []
    for _ in range(args.count * 5):
        surname = sample_surname(surnames, rng)
        for _ in range(50):
            given = generate_given(model, char2idx, idx2char, gid, rng, args.temp, args.topk)
            if not given:
                break
            full = surname + given
            if full in seen:
                continue
            seen.add(full)
            names.append((surname, given, full))
            break
        if len(names) == args.count:
            break

    for surname, given, full in names:
        print(full)
    n_novel = sum(1 for _, _, f in names if f not in train_names)
    print(f"\n({len(names)} 个，其中不在训练集中的新名 {n_novel} 个)")


if __name__ == "__main__":
    main()