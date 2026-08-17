import argparse
import csv
import random

import torch

from generate_names import GENDER_ID, load_artifacts, sample_surname, generate_given


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=10000)
    ap.add_argument("--gender", choices=["男", "女"], default="男")
    ap.add_argument("--temp", type=float, default=1.2)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="name_model.pt")
    args = ap.parse_args()

    model, char2idx, idx2char, surnames = load_artifacts(args.model)
    train_names = set()
    for r in csv.reader(open("clean.csv", encoding="utf-8-sig")):
        train_names.add(r[0])

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    gid = GENDER_ID[args.gender]

    seen = set(train_names)
    names, attempts = [], 0
    while len(names) < args.count and attempts < args.count * 20:
        attempts += 1
        sur = sample_surname(surnames, rng)
        for _ in range(50):
            given = generate_given(model, char2idx, idx2char, gid, rng, args.temp, args.topk)
            if not given:
                break
            full = sur + given
            if full in seen:
                continue
            seen.add(full)
            names.append(full)
            break

    n_novel = sum(1 for n in names if n not in train_names)
    print(f"请求 {args.count} 个，成功 {len(names)} 个（唯一）")
    print(f"总尝试 {attempts} 次，重试率 {(1 - len(names)/attempts)*100:.2f}%")
    print(f"新名率（不在训练集）: {n_novel/len(names)*100:.2f}%")
    print(f"批量内重复: {args.count - len(set(names))} 个")

    raw = []
    for _ in range(args.count):
        sur = sample_surname(surnames, rng)
        given = generate_given(model, char2idx, idx2char, gid, rng, args.temp, args.topk)
        if given:
            raw.append(sur + given)
    print(f"不去重的原始生成 {len(raw)} 个，唯一 {len(set(raw))} 个，原始重名率 {(1 - len(set(raw))/len(raw))*100:.2f}%")

    for i, n in enumerate(names[:20]):
        print(n)


if __name__ == "__main__":
    main()