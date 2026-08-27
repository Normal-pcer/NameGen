import csv, json, random, torch, torch.nn.functional as F
from train_pinyin_model import (PinyinNameModel, BOS, EOS, split_reading)

art = torch.load("name_model_pinyin.pt", weights_only=False, map_location="cpu")
cfg = art["config"]
model = PinyinNameModel(len(art["char2idx"]), cfg["n_syl"], cfg["n_tone"],
                        embed=cfg["embed"], hidden=cfg["hidden"],
                        syl_embed=64, tone_embed=16)
model.load_state_dict(art["state_dict"]); model.eval()
c2i, i2c = art["char2idx"], art["idx2char"]
syl2i = art["phonetic"]["syllable2idx"]
pmap = art["phonetic"]["pinyin_map"]
surname_dist = art["surname_dist"]


def phon(c):
    if c in pmap:
        sy, tn = split_reading(pmap[c]["reading"])
        return syl2i.get(sy, 0), tn, pmap[c]["d"]
    return 0, 0, 0.0


def gen_full(gid, rng, temp=1.2, topk=50, max_len=3):
    s = rng.choices([x for x, _ in surname_dist], weights=[c for _, c in surname_dist], k=1)[0]
    h = None
    ctx = [BOS] + list(s)
    for c in ctx:  # 用姓氏作上下文（首 token）
        px, pt, pd = phon(c)
        x = torch.tensor([[c2i[c]]]); g = torch.tensor([gid])
        pxt = torch.tensor([[px]]); ptt = torch.tensor([[pt]]); pdt = torch.tensor([[pd]])
        logits, h = model.step(x, g, pxt, ptt, pdt, h)
    last = ctx[-1]
    out = []
    for _ in range(max_len):
        px, pt, pd = phon(last)
        x = torch.tensor([[c2i[last]]]); g = torch.tensor([gid])
        pxt = torch.tensor([[px]]); ptt = torch.tensor([[pt]]); pdt = torch.tensor([[pd]])
        logits, h = model.step(x, g, pxt, ptt, pdt, h)
        logits = logits / temp
        k = min(topk, logits.size(-1))
        topv, _ = torch.topk(logits, k)
        logits[logits < topv[:, -1].unsqueeze(-1)] = float("-inf")
        probs = F.softmax(logits, -1).squeeze(0)
        ni = torch.multinomial(probs, 1).item()
        if i2c[ni] == EOS:
            break
        out.append(i2c[ni]); last = i2c[ni]
    return s + "".join(out)


def show(gid, label, n=15):
    rng = random.Random(7)
    print("=== %s ===" % label)
    for _ in range(n):
        nm = gen_full(gid, rng)
        py = "".join(pmap[c]["reading"] for c in nm if c in pmap)
        print("  %s  %s" % (nm, py))


show(0, "男")
show(1, "女")
