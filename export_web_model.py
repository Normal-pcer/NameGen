"""将姓名模型导出为网页静态资源：单步 ONNX 图 + 词表/姓氏分布 JSON。

用法：
  python export_web_model.py                      # 默认导出 v1 -> web/assets/
  python export_web_model.py --kind pinyin       # 导出拼音增强版 -> web/assets-pinyin/
  python export_web_model.py --model name_model_pinyin.pt --kind pinyin \
                             --out web/assets-pinyin

v1 产物（web/assets/）：
  model.onnx      单步推理图 (x, g, h) -> (logits, h_new)
  vocab.json / surnames.json / meta.json
 拼音版产物（web/assets-pinyin/）：
   model.onnx      单步推理图 (x, g, px, pt, pd, gp, h) -> (logits, h_new)
                   （推理端以 guided 模式把真实读音喂回：px/pt/pd 来自 pinyin_table.json，
                   gp = 已输入名用字数；唤醒训练到的音律建模）
   vocab.json / surnames.json / meta.json(kind="pinyin")
   pinyin_table.json  字 -> [音节idx, 声调idx, d]，供推理端查表喂回
   tones.json         字 -> 声调(1-4,0=未知)，供“避免同调连读”约束（v1/v2 共用）
 前端 core.js 按 meta.kind 选择对应的 step 封装与采样逻辑。
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from genname.model import EOS, BOS, GENDER_ID, NameModel, PinyinNameModel
from train_pinyin_model import (  # 复用训练期的拼音索引构造，保证推理端喂回的索引与训练完全一致
    build_surname_phonetic,
    build_phonetic,
    split_reading,
    load_data,
)


class StepWrapper(nn.Module):
    """与 genname.model.NameModel.step 等价，但输出保留序列维并显式传入隐状态。"""

    def __init__(self, model: NameModel):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, x, g, h):
        e = torch.cat(
            [self.model.char_emb(x), self.model.gender_emb(g).unsqueeze(1)],
            dim=-1,
        )
        h_new, _ = self.model.gru(e, h)
        return self.model.out(h_new), h_new


class PinyinStepWrapper(nn.Module):
    """拼音增强模型的单步封装：输入含拼音通道与位置 gp，推理端以 guided 模式喂回真实读音。"""

    def __init__(self, model: PinyinNameModel):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, x, g, px, pt, pd, gp, h):
        e = self.model._embed(x, px, pt, pd, g, gp)
        h_new, _ = self.model.gru(e, h)
        return self.model.out(h_new), h_new


def export_onnx(wrapper, char2idx, hidden, path, input_names, output_names):
    args = (
        torch.tensor([[char2idx[BOS]]], dtype=torch.int64),
        torch.tensor([GENDER_ID["男"]], dtype=torch.int64),
        torch.tensor([[0]], dtype=torch.int64),   # px（占位，推理为 0）
        torch.tensor([[0]], dtype=torch.int64),   # pt（占位，推理为 0）
        torch.zeros(1, 1),                        # pd（占位，推理为 0）
        torch.tensor([[0]], dtype=torch.int64),   # gp（占位）
        torch.zeros(1, 1, hidden),
    )
    common = dict(input_names=input_names, output_names=output_names, opset_version=17)
    try:
        torch.onnx.export(wrapper, args, path, dynamo=False, **common)
        print("ONNX 导出完成（legacy TorchScript 路径）")
    except Exception as exc:  # noqa: BLE001
        print(f"legacy 导出失败（{type(exc).__name__}: {exc}），改用 dynamo 路径", file=sys.stderr)
        torch.onnx.export(wrapper, args, path, dynamo=True, **common)
        print("ONNX 导出完成（dynamo 路径）")


def verify_parity_v1(wrapper, char2idx, path):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    for gender, gid in GENDER_ID.items():
        x = torch.tensor([[char2idx[BOS]]], dtype=torch.int64)
        g = torch.tensor([gid], dtype=torch.int64)
        h = torch.zeros(1, 1, wrapper.model.gru.hidden_size)
        for _ in range(4):
            logits_t, h_t = wrapper(x, g, h)
            logits_o, h_o = sess.run(
                None,
                {
                    "x": x.numpy().astype(np.int64),
                    "g": g.numpy().astype(np.int64),
                    "h": h.numpy(),
                },
            )
            worst = max(worst, float(np.max(np.abs(logits_t.numpy() - logits_o))))
            nxt = int(torch.argmax(logits_t[0, 0]))
            if nxt == char2idx[EOS]:
                break
            x = torch.tensor([[nxt]], dtype=torch.int64)
            h = h_t
    print(f"PyTorch↔ONNX 最大绝对误差: {worst:.3e}")
    if worst >= 1e-4:
        raise SystemExit("数值误差超阈值，导出结果不可信")


def verify_parity_pinyin(wrapper, char2idx, path):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    H = wrapper.model.gru.hidden_size
    for gender, gid in GENDER_ID.items():
        x = torch.tensor([[char2idx[BOS]]], dtype=torch.int64)
        g = torch.tensor([gid], dtype=torch.int64)
        h = torch.zeros(1, 1, H)
        z = torch.zeros(1, 1, dtype=torch.int64)
        zf = torch.zeros(1, 1)
        gp = torch.tensor([[0]], dtype=torch.int64)
        for _ in range(4):
            logits_t, h_t = wrapper(x, g, z, z, zf, gp, h)
            logits_o, h_o = sess.run(
                None,
                {
                    "x": x.numpy().astype(np.int64),
                    "g": g.numpy().astype(np.int64),
                    "px": z.numpy().astype(np.int64),
                    "pt": z.numpy().astype(np.int64),
                    "pd": zf.numpy().astype(np.float32),
                    "gp": gp.numpy().astype(np.int64),
                    "h": h.numpy(),
                },
            )
            worst = max(worst, float(np.max(np.abs(logits_t.numpy() - logits_o))))
            nxt = int(torch.argmax(logits_t[0, 0]))
            if nxt == char2idx[EOS]:
                break
            x = torch.tensor([[nxt]], dtype=torch.int64)
            h = h_t
    print(f"PyTorch↔ONNX 最大绝对误差: {worst:.3e}")
    if worst >= 1e-4:
        raise SystemExit("数值误差超阈值，导出结果不可信")


def dump_assets(art, out_dir, kind=None, pinyin_map=None, surname_phonetic=None,
                syllable2idx=None):
    char2idx = art["char2idx"]
    idx2char = {int(k): v for k, v in art["idx2char"].items()}
    vocab_size = len(char2idx)

    chars = [""] * vocab_size
    for ch, i in char2idx.items():
        chars[int(i)] = ch
    missing = [i for i, c in enumerate(chars) if c == ""]
    if missing:
        raise SystemExit(f"char2idx 与 idx2char 不一致，缺失下标: {missing[:5]}")

    meta = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": os.path.basename(args.model),
        "vocab_size": vocab_size,
        "embed": art["config"]["embed"],
        "hidden": art["config"]["hidden"],
        "n_genders": 2,
        "bos_id": int(char2idx[BOS]),
        "eos_id": int(char2idx[EOS]),
        "val_ppl": (art.get("meta") or {}).get("val_ppl"),
        "kind": kind or "v1",
    }

    payloads = {
        "vocab.json": {"chars": chars},
        "surnames.json": {"surnames": [[s, int(c)] for s, c in art["surname_dist"]]},
        "meta.json": meta,
    }

    # 每个字的声调（1-4，0=未知），用于生成端“避免同调连读”约束（v1/v2 都需要）。
    if pinyin_map is not None and surname_phonetic is not None:

        def tone_of(ch):
            if ch in surname_phonetic:
                return surname_phonetic[ch][1]
            if ch in pinyin_map:
                return split_reading(pinyin_map[ch]["reading"])[1]
            return 0

        tones = {ch: tone_of(ch) for ch in char2idx}
        payloads["tones.json"] = {"tones": tones}

    # 拼音增强版额外导出「字 -> [音节idx, 声调idx, d]」表，
    # 使推理端以 guided 模式把真实读音喂回模型（唤醒训练到的音律建模）。
    if kind == "pinyin" and syllable2idx is not None and pinyin_map is not None:

        def phon_of(ch):
            if ch in surname_phonetic:
                sy, tn, d = surname_phonetic[ch]
                return [syllable2idx.get(sy, 0), tn, d]
            if ch in pinyin_map:
                sy, tn = split_reading(pinyin_map[ch]["reading"])
                return [syllable2idx.get(sy, 0), tn, pinyin_map[ch]["d"]]
            return [0, 0, 0.0]

        pinyin_table = {ch: phon_of(ch) for ch in char2idx}
        payloads["pinyin_table.json"] = {"table": pinyin_table}
    written = []
    for name, payload in payloads.items():
        p = os.path.join(out_dir, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        written.append(p)

    total_surname = sum(c for _, c in art["surname_dist"])
    print(
        f"词表 {vocab_size} 字符，姓氏 {len(art['surname_dist'])} 个"
        f"（总样本 {total_surname}），BOS={meta['bos_id']} EOS={meta['eos_id']}"
        + (f"，kind={kind}" if kind else "")
    )
    return written


def main():
    global args
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="name_model.pt", help="模型 checkpoint 路径")
    ap.add_argument("--out", default=None, help="输出目录（默认 web/assets 或 web/assets-pinyin）")
    ap.add_argument("--kind", choices=["v1", "pinyin"], default="v1", help="导出哪种模型")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    if args.out:
        out_dir = args.out
    else:
        out_dir = os.path.join(root, "web", "assets-pinyin" if args.kind == "pinyin" else "assets")
    os.makedirs(out_dir, exist_ok=True)

    art = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg = art["config"]

    # 复用训练期构造逻辑，得到与训练完全一致的拼音索引，供推理端 guided 模式使用。
    pinyin_map = json.load(open("pinyin_map.json", encoding="utf-8"))
    surname_override = json.load(open("surname_override.json", encoding="utf-8"))
    surname_dist, _ = load_data("clean.csv")
    surname_phonetic = build_surname_phonetic(surname_dist, pinyin_map, surname_override)
    syllable2idx, _ = build_phonetic(pinyin_map, surname_phonetic)

    if args.kind == "pinyin":
        model = PinyinNameModel(
            len(art["char2idx"]), cfg["n_syl"], cfg["n_tone"],
            embed=cfg["embed"], hidden=cfg["hidden"],
            syl_embed=cfg["syi_embed"], tone_embed=cfg["tone_embed"],
            pos_dim=cfg.get("pos_dim", 24), pos_max=cfg.get("pos_max", 5),
            channel_dropout=0.0,
        )
        model.load_state_dict(art["state_dict"])
        model.eval()
        wrapper = PinyinStepWrapper(model)
        input_names = ["x", "g", "px", "pt", "pd", "gp", "h"]
        path_onnx = os.path.join(out_dir, "model.onnx")
        export_onnx(wrapper, art["char2idx"], cfg["hidden"], path_onnx, input_names, ["logits", "h_new"])
        verify_parity_pinyin(wrapper, art["char2idx"], path_onnx)
    else:
        model = NameModel(len(art["char2idx"]), **cfg)
        model.load_state_dict(art["state_dict"])
        model.eval()
        wrapper = StepWrapper(model)
        input_names = ["x", "g", "h"]
        path_onnx = os.path.join(out_dir, "model.onnx")
        export_onnx(wrapper, art["char2idx"], cfg["hidden"], path_onnx, input_names, ["logits", "h_new"])
        verify_parity_v1(wrapper, art["char2idx"], path_onnx)

    json_paths = dump_assets(
        art, out_dir, kind=args.kind,
        pinyin_map=pinyin_map, surname_phonetic=surname_phonetic,
        syllable2idx=syllable2idx,
    )

    print("\n生成文件：")
    for p in [path_onnx] + json_paths:
        print(f"  {os.path.relpath(p, root)}  ({os.path.getsize(p) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
