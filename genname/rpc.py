import json
import sys

from .tool import GenName, default_model_path

PROTOCOL_VERSION = "1.0"


def respond(id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    print(json.dumps(msg, ensure_ascii=False), flush=True)


def handle(tool, req):
    method = req.get("method")
    params = req.get("params") or {}
    if method == "ping":
        return {"pong": True, "protocol": PROTOCOL_VERSION}
    if method == "info":
        return tool.info()
    if method == "generate":
        return {"names": tool.generate(**params)}
    raise ValueError(f"未知方法: {method}")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=default_model_path())
    args = ap.parse_args(argv)
    tool = GenName(model_path=args.model)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            respond(None, error={"code": -32700, "message": f"解析失败: {e}"})
            continue
        if req.get("method") == "exit":
            break
        try:
            result = handle(tool, req)
            respond(req.get("id"), result=result)
        except Exception as e:
            respond(req.get("id"), error={"code": -32602, "message": str(e)})


if __name__ == "__main__":
    main(sys.argv[1:])