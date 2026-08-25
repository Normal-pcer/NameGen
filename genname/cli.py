import argparse
import json

from .rpc import main as rpc_main
from .tool import GenName, default_model_path


def cmd_generate(args):
    tool = GenName.load(args.model)
    names = tool.generate(
        gender=args.gender,
        count=args.count,
        temp=args.temp,
        topk=args.topk,
        seed=args.seed,
        given_len=args.given_len,
        top_surnames=args.top_surnames,
    )
    if args.json:
        print(json.dumps({"names": names}, ensure_ascii=False))
    else:
        for n in names:
            print(n)


def cmd_info(args):
    tool = GenName.load(args.model)
    info = tool.info()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        for k, v in info.items():
            print(f"{k}: {v}")


def main():
    ap = argparse.ArgumentParser(prog="genname", description="GenName 中文姓名生成工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate", help="生成名字")
    p.add_argument("--model", default=default_model_path())
    p.add_argument("--gender", choices=["男", "女", "male", "female", "m", "f"], default="男", help="男/male/m 或 女/female/f")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--temp", type=float, default=1.2)
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--given-len", type=int, default=2, help="名字固定字数（默认 2，即 姓+2字名）")
    p.add_argument("--top-surnames", type=int, default=100, help="只从前 N 个高频姓氏中采样，0 表示不限制")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("info", help="查看模型信息")
    p.add_argument("--model", default=default_model_path())
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_info)

    p = sub.add_parser("serve-stdio", help="JSON-RPC over stdio 服务")
    p.add_argument("--model", default=default_model_path())
    p.set_defaults(fn=lambda a: rpc_main(["--model", a.model]))

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()