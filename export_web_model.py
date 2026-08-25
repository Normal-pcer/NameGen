"""将 name_model.pt 导出为网页静态资源：单步 ONNX 图 + 词表/姓氏分布 JSON。

产物写入 web/assets/：
  model.onnx      单步推理图 (x, g, h) -> (logits, h_new)，采样循环由前端 JS 实现
  vocab.json      下标即 token id 的字符数组
  surnames.json   姓氏频次分布 [[姓, 次数], ...]
  meta.json       结构元信息（BOS/EOS id、词表大小等）

用法：python export_web_model.py [--model name_model.pt]
"""

import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from genname.model import EOS, BOS, GENDER_ID, NameModel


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


def export_onnx(wrapper, char2idx, hidden, path):
    args = (
        torch.tensor([[char2idx[BOS]]], dtype=torch.int64),
        torch.tensor([GENDER_ID["男"]], dtype=torch.int64),
        torch.zeros(1, 1, hidden),
    )
    common = dict(
        input_names=["x", "g", "h"],
        output_names=["logits", "h_new"],
        opset_version=17,
    )
    try:
        torch.onnx.export(wrapper, args, path, dynamo=False, **common)
        print("ONNX 导出完成（legacy TorchScript 路径）")
    except Exception as exc:  # noqa: BLE001 - 新版 torch 可能移除 legacy 路径
        print(f"legacy 导出失败（{type(exc).__name__}: {exc}），改用 dynamo 路径", file=sys.stderr)
        torch.onnx.export(wrapper, args, path, dynamo=True, **common)
        print("ONNX 导出完成（dynamo 路径）")


def verify_parity(wrapper, char2idx, path):
    """逐步对比 PyTorch 与 onnxruntime 输出，确保数值一致。"""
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


def dump_assets(art, out_dir):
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
    )
    return written


def main():
    global args  # noqa: PLW0603 - dump_assets 读取命令行参数
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="name_model.pt", help="模型 checkpoint 路径")
    parser.add_argument("--out", default=None, help="输出目录（默认 web/assets）")
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out or os.path.join(root, "web", "assets")
    os.makedirs(out_dir, exist_ok=True)

    art = torch.load(args.model, weights_only=False, map_location="cpu")
    cfg = art["config"]
    model = NameModel(len(art["char2idx"]), **cfg)
    model.load_state_dict(art["state_dict"])
    model.eval()
    wrapper = StepWrapper(model)

    path_onnx = os.path.join(out_dir, "model.onnx")
    export_onnx(wrapper, art["char2idx"], cfg["hidden"], path_onnx)
    verify_parity(wrapper, art["char2idx"], path_onnx)
    json_paths = dump_assets(art, out_dir)

    print("\n生成文件：")
    for p in [path_onnx] + json_paths:
        print(f"  {os.path.relpath(p, root)}  ({os.path.getsize(p) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
