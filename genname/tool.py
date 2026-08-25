import csv
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

from .model import BOS, EOS, GENDER_ID, GENDER_NAME, NameModel, normalize_gender


def sample_surname(surnames, rng):
    pairs = [s for s, _ in surnames]
    weights = [c for _, c in surnames]
    return rng.choices(pairs, weights=weights, k=1)[0]


def generate_given(
    model, char2idx, idx2char, gid, rng, temp=1.2, top_k=50, max_len=3, given_len=None
):
    with torch.no_grad():
        h = None
        x = torch.tensor([[char2idx[BOS]]])
        gt = torch.tensor([gid])
        chars = []
        for _ in range(max_len):
            if given_len is not None and len(chars) >= given_len:
                break
            logits, h = model.step(x, gt, h)
            logits = logits / temp
            if given_len is not None:
                logits[0, char2idx[EOS]] = float("-inf")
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


def default_model_path():
    env = os.environ.get("GENNAME_MODEL")
    if env:
        return env
    if os.path.exists("name_model.pt"):
        return "name_model.pt"
    exe_dir = os.path.dirname(sys.executable)
    if os.path.exists(os.path.join(exe_dir, "name_model.pt")):
        return os.path.join(exe_dir, "name_model.pt")
    base = getattr(sys, "_MEIPASS", None)
    if base:
        bundled = os.path.join(base, "name_model.pt")
        if os.path.exists(bundled):
            return bundled
    return "name_model.pt"


class GenName:
    def __init__(self, model_path="name_model.pt", seen_data=None):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"模型文件不存在: {model_path}（可用 GENNAME_MODEL 环境变量或 --model 指定）"
            )
        art = torch.load(model_path, weights_only=False)
        self.model_path = os.path.abspath(model_path)
        self.model = NameModel(len(art["char2idx"]), **art["config"])
        self.model.load_state_dict(art["state_dict"])
        self.model.eval()
        self.char2idx = art["char2idx"]
        self.idx2char = {int(k): v for k, v in art["idx2char"].items()}
        self.surnames = [(s, c) for s, c in art["surname_dist"]]
        self.meta = art.get("meta", {})
        self._seen_names = set()
        self._seen_source = None
        if seen_data:
            self._load_seen(seen_data)
        elif os.path.exists(os.path.join(os.path.dirname(self.model_path), "clean.csv")):
            self._load_seen(os.path.join(os.path.dirname(self.model_path), "clean.csv"))

    def _load_seen(self, path):
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.reader(f):
                if row and row[0] and row[0] != "姓名":
                    self._seen_names.add(row[0])
        self._seen_source = os.path.abspath(path)

    @classmethod
    def load(cls, model_path="name_model.pt", seen_data=None):
        return cls(model_path, seen_data)

    def generate(
        self,
        gender,
        count=20,
        temp=1.2,
        topk=50,
        dedup=True,
        seed=None,
        retry=5,
        given_len=2,
        top_surnames=100,
    ):
        gender = normalize_gender(gender)
        rng = random.Random(seed)
        torch.manual_seed(seed if seed is not None else random.randint(0, 2**31))
        gid = GENDER_ID[gender]
        surnames = self.surnames
        if top_surnames:
            surnames = sorted(surnames, key=lambda x: -x[1])[:top_surnames]
        seen = set(self._seen_names) if dedup else set()
        names = []
        for _ in range(max(count * retry, 1)):
            surname = sample_surname(surnames, rng)
            for _ in range(50):
                given = generate_given(
                    self.model,
                    self.char2idx,
                    self.idx2char,
                    gid,
                    rng,
                    temp,
                    topk,
                    max_len=given_len + 1,
                    given_len=given_len,
                )
                if not given:
                    break
                full = surname + given
                if full in seen:
                    continue
                seen.add(full)
                names.append(full)
                break
            if len(names) == count:
                break
        return names

    def info(self):
        return {
            "model": self.model_path,
            "version": self.meta.get("time", ""),
            "val_ppl": self.meta.get("val_ppl"),
            "vocab": len(self.char2idx),
            "surnames": len(self.surnames),
            "seen_names": len(self._seen_names),
            "seen_source": self._seen_source,
            "params": sum(p.numel() for p in self.model.parameters()),
        }