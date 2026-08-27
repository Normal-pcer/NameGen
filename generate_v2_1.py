"""v2.1 推理：起名 + 评分，拼音由模型自预测、零查表。

- 生成：按样本分布随机抽姓氏作首 token，逐字生成；每步把刚生成字的(模型自预测)拼音
  作为下一步上下文，让模型「读着前面的读音」决定下一字。字形为主，读音为软参考。
- 评分：把全名喂进模型(教师强制)，算平均负对数似然(NLL)；越低越符合大众起名规律，
  读音难听/字形怪异都会抬高 NLL。无规则表、无外部字典。
- 二者共用同一模型、同一套自预测拼音上下文。

用法:
  venv/Scripts/python.exe generate_v2_1.py gen   --gender 男 --count 20 --seed 0
  venv/Scripts/python.exe generate_v2_1.py score --name 柳留游 --gender 男
  venv/Scripts/python.exe generate_v2_1.py probe
"""
import argparse
import math
import random

import torch
import torch.nn.functional as F

from genname.model import PinyinNameModel, BOS, EOS, GENDER_ID
from genname.surnames import COMPOUND

ARTIFACT = "name_model_v2_1.pt"


def split_name(name):
    """切分姓/名（与网页端共用复姓表）：复姓优先，否则取首字为姓。"""
    for c in COMPOUND:
        if name.startswith(c) and len(name) > len(c):
            return c, name[len(c):]
    return name[0], name[1:]


def load(path):
    art = torch.load(path, weights_only=False)
    c = art["config"]
    model = PinyinNameModel(
        len(art["char2idx"]), c["n_syl"], c["n_tone"],
        embed=c["embed"], syl_embed=c["syl_embed"], tone_embed=c["tone_embed"],
        hidden=c["hidden"], pos_dim=c["pos_dim"], pos_max=c["pos_max"],
        channel_dropout=0.0,
    )
    model.load_state_dict(art["state_dict"])
    model.eval()
    return model, art


def _step(model, x_idx, gid, px, pt, pd, gp, h):
    x = torch.tensor([[x_idx]], dtype=torch.long)
    g = torch.tensor([gid], dtype=torch.long)
    pxi = torch.tensor([[px]], dtype=torch.long)
    pti = torch.tensor([[pt]], dtype=torch.long)
    pdi = torch.tensor([[pd]], dtype=torch.float)
    gpi = torch.tensor([[gp]], dtype=torch.long)
    with torch.no_grad():
        cl, sl, tl, h = model.step(x, g, pxi, pti, pdi, gpi, h)
    return cl, sl, tl, h


def _predict_pinyin(sl, tl):
    return int(sl.argmax(-1).item()), int(tl.argmax(-1).item())


def sample_surname(surname_dist, rng):
    pairs = [s for s, _ in surname_dist]
    weights = [c for _, c in surname_dist]
    return rng.choices(pairs, weights=weights, k=1)[0]


def generate(model, art, gid, rng, surname=None, temp=0.9, top_k=20, max_len=3,
             eos1_factor=0.9, length=None):
    char2idx = art["char2idx"]
    pos_max = art["config"]["pos_max"]
    eos_idx = char2idx[EOS]
    if surname is None:
        surname = sample_surname(art["surname_dist"], rng)
    h = None
    cl, sl, tl, h = _step(model, char2idx[BOS], gid, 0, 0, 1.0, 0, h)
    npx, npt = _predict_pinyin(sl, tl)
    for k, c in enumerate(surname):
        cidx = char2idx[c]
        cl, sl, tl, h = _step(model, cidx, gid, npx, npt, 1.0, min(k + 1, pos_max), h)
        npx, npt = _predict_pinyin(sl, tl)
    given = []
    eff_max = length if length is not None else max_len
    for step_i in range(eff_max):
        logits = cl / temp
        if length is not None:
            logits[0, eos_idx] = float("-inf")  # 定长：中途不允许停
        else:
            if step_i == 0:
                logits[0, eos_idx] = float("-inf")  # 不允许生成 0 字名
            elif step_i == 1 and eos1_factor != 1.0:
                logits[0, eos_idx] *= eos1_factor   # 抑制「单字名」倾向
        k = min(top_k, logits.size(-1))
        topv, _ = torch.topk(logits, k)
        logits[logits < topv[:, -1]] = float("-inf")
        probs = F.softmax(logits, dim=-1).squeeze(0)
        idx = torch.multinomial(probs, 1).item()
        ch = art["idx2char"][idx]
        if ch == EOS:
            break
        given.append(ch)
        if length is not None and step_i == length - 1:
            break
        cl, sl, tl, h = _step(model, idx, gid, npx, npt, 1.0,
                              min(len(surname) + step_i + 1, pos_max), h)
        npx, npt = _predict_pinyin(sl, tl)
    return surname, "".join(given), surname + "".join(given)


def score(model, art, name, gid):
    char2idx = art["char2idx"]
    pos_max = art["config"]["pos_max"]
    if any(c not in char2idx for c in name):
        return None
    # 评分只看「名部分 + EOS」的平均 NLL，排除姓自身 token：
    # 这样分数衡量的是「给定姓之后，名的搭配/顺口度」，而非姓的稀有度。
    surname, _ = split_name(name)
    s_len = len(surname)
    h = None
    cl, sl, tl, h = _step(model, char2idx[BOS], gid, 0, 0, 1.0, 0, h)
    npx, npt = _predict_pinyin(sl, tl)
    total, n = 0.0, 0
    for i, c in enumerate(name):
        cidx = char2idx[c]
        if i >= s_len:  # 仅名用字（及随后的 EOS 步）计入惊讶度
            logp = F.log_softmax(cl, dim=-1)[0, cidx].item()
            total += logp
            n += 1
        cl, sl, tl, h = _step(model, cidx, gid, npx, npt, 1.0, min(i + 1, pos_max), h)
        npx, npt = _predict_pinyin(sl, tl)
    eos = char2idx[EOS]
    logp_eos = F.log_softmax(cl, dim=-1)[0, eos].item()
    total += logp_eos
    n += 1
    return -total / n  # 平均 NLL（仅名部分），越低越好


def probe(model, art):
    twisters = ["柳留游", "史时仕", "范帆帆", "胡湖湖", "李丽丽"]
    pleasant = ["林清越", "苏沐辰", "沈亦舟", "顾婉宁", "陈嘉言"]
    for label, names in [("绕口(应高NLL/低分)", twisters), ("顺口(应低NLL/高分)", pleasant)]:
        print(f"== {label} ==")
        for nm in names:
            s_m = score(model, art, nm, GENDER_ID["男"])
            s_f = score(model, art, nm, GENDER_ID["女"])
            fm = f"{math.exp(-s_m)*100:.1f}" if s_m is not None else "NA"
            ff = f"{math.exp(-s_f)*100:.1f}" if s_f is not None else "NA"
            print(f"  {nm}: 男NLL={s_m:.3f}(契合{fm})  女NLL={s_f:.3f}(契合{ff})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=ARTIFACT)
    sub = ap.add_subparsers(dest="mode", required=True)

    g = sub.add_parser("gen")
    g.add_argument("--count", type=int, default=20)
    g.add_argument("--gender", choices=["男", "女"], default="男")
    g.add_argument("--temp", type=float, default=0.9)
    g.add_argument("--topk", type=int, default=20)
    g.add_argument("--surname", default=None)
    g.add_argument("--len", type=int, default=None, help="指定「名」的字数(1/2/3)；不填则由模型自定长度")
    g.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("score")
    s.add_argument("--name", required=True)
    s.add_argument("--gender", choices=["男", "女"], default="男")

    sub.add_parser("probe")

    args = ap.parse_args()
    model, art = load(args.model)

    if args.mode == "gen":
        rng = random.Random(args.seed)
        gid = GENDER_ID[args.gender]
        sur = args.surname
        if sur and any(c not in art["char2idx"] for c in sur):
            print(f"警告: 姓氏「{sur}」含未知字，改为按分布随机采样")
            sur = None
        seen, out, attempts = set(), [], 0
        while len(out) < args.count and attempts < args.count * 20:
            attempts += 1
            _, given, full = generate(model, art, gid, rng, surname=sur,
                                      temp=args.temp, top_k=args.topk,
                                      length=args.len)
            if full in seen:
                continue
            seen.add(full)
            out.append(full)
        for f in out:
            print(f)
    elif args.mode == "score":
        gid = GENDER_ID[args.gender]
        nll = score(model, art, args.name, gid)
        if nll is None:
            print("名字含未知字符，无法评分")
        else:
            print(f"{args.name} ({args.gender})  avgNLL={nll:.4f}  契合度={math.exp(-nll)*100:.2f}")
    elif args.mode == "probe":
        probe(model, art)


if __name__ == "__main__":
    main()
