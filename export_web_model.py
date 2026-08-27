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
                  （推理时 px/pt/pd 全 0，gp = 已输入名用字数，table-free）
  vocab.json / surnames.json / meta.json(kind="pinyin")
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
    """拼音增强模型的单步封装：输入含拼音通道与位置 gp，推理时拼音通道置 0。"""

    def __init__(self, model: PinyinNameModel):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, x, g, px, pt, pd, gp, h):
        e = self.model._embed(x, px, pt, pd, g, gp)
        h_new, _ = self.model.gru(e, h)
        return self.model.out(h_new), h_new


class PinyinV21StepWrapper(nn.Module):
    """v2.1 单步封装：额外输出拼音辅头(syl/tone)，推理时拼音由模型自预测、零查表。"""

    def __init__(self, model: PinyinNameModel):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, x, g, px, pt, pd, gp, h):
        cl, sl, tl, h_new = self.model.step(x, g, px, pt, pd, gp, h)
        return cl, sl, tl, h_new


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


def verify_parity_pinyin_v21(wrapper, char2idx, path):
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
        npx, npt = z, z
        for _ in range(4):
            logits_t, syl_t, tone_t, h_t = wrapper(x, g, npx, npt, zf, gp, h)
            logits_o, syl_o, tone_o, h_o = sess.run(
                None,
                {
                    "x": x.numpy().astype(np.int64),
                    "g": g.numpy().astype(np.int64),
                    "px": npx.numpy().astype(np.int64),
                    "pt": npt.numpy().astype(np.int64),
                    "pd": zf.numpy().astype(np.float32),
                    "gp": gp.numpy().astype(np.int64),
                    "h": h.numpy(),
                },
            )
            worst = max(
                worst,
                float(np.max(np.abs(logits_t.numpy() - logits_o))),
                float(np.max(np.abs(syl_t.numpy() - syl_o))),
                float(np.max(np.abs(tone_t.numpy() - tone_o))),
            )
            nxt = int(torch.argmax(logits_t[0, 0]))
            if nxt == char2idx[EOS]:
                break
            npx = torch.tensor([[int(syl_t.argmax(-1))]], dtype=torch.int64)
            npt = torch.tensor([[int(tone_t.argmax(-1))]], dtype=torch.int64)
            x = torch.tensor([[nxt]], dtype=torch.int64)
            h = h_t
    print(f"PyTorch↔ONNX 最大绝对误差(含拼音辅头): {worst:.3e}")
    if worst >= 1e-4:
        raise SystemExit("数值误差超阈值，导出结果不可信")


def dump_assets(art, out_dir, kind=None):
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
        "pos_max": int(art["config"].get("pos_max", 6)),
    }

    payloads = {
        "vocab.json": {"chars": chars},
        "surnames.json": {"surnames": [[s, int(c)] for s, c in art["surname_dist"]]},
        "meta.json": meta,
    }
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
    ap.add_argument("--out", default=None, help="输出目录（默认 web/assets* 下）")
    ap.add_argument("--kind", choices=["v1", "pinyin", "pinyin-v2_1"], default="v1", help="导出哪种模型")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    if args.out:
        out_dir = args.out
    elif args.kind == "pinyin-v2_1":
        out_dir = os.path.join(root, "web", "assets-pinyin-v2_1")
    elif args.kind == "pinyin":
        out_dir = os.path.join(root, "web", "assets-pinyin")
    else:
        out_dir = os.path.join(root, "web", "assets")
    os.makedirs(out_dir, exist_ok=True)

    art = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg = art["config"]
    syl_embed = cfg.get("syl_embed", cfg.get("syi_embed", 64))

    if args.kind in ("pinyin", "pinyin-v2_1"):
        model = PinyinNameModel(
            len(art["char2idx"]), cfg["n_syl"], cfg["n_tone"],
            embed=cfg["embed"], hidden=cfg["hidden"],
            syl_embed=syl_embed, tone_embed=cfg.get("tone_embed", 16),
            pos_dim=cfg.get("pos_dim", 24), pos_max=cfg.get("pos_max", 5),
            channel_dropout=0.0,
        )
        model.load_state_dict(art["state_dict"])
        model.eval()
        if args.kind == "pinyin-v2_1":
            wrapper = PinyinV21StepWrapper(model)
            input_names = ["x", "g", "px", "pt", "pd", "gp", "h"]
            path_onnx = os.path.join(out_dir, "model.onnx")
            export_onnx(wrapper, art["char2idx"], cfg["hidden"], path_onnx,
                        input_names, ["logits", "syl", "tone", "h_new"])
            verify_parity_pinyin_v21(wrapper, art["char2idx"], path_onnx)
        else:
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

    json_paths = dump_assets(art, out_dir, kind=args.kind)

    print("\n生成文件：")
    for p in [path_onnx] + json_paths:
        print(f"  {os.path.relpath(p, root)}  ({os.path.getsize(p) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
