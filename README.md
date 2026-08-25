# GenName

基于字符级 GRU 小模型的真实风格中文姓名生成工具。给定性别，批量生成自然、大概率不重样的名字。

模型仅 ~55 万参数，CPU 秒级推理，无 GPU 依赖。

## 特性

- 姓氏按真实频次分布采样（含复姓），名字由 GRU 生成，性别条件控制
- top-k + 温度采样，默认参数经梯度实验调优（见 `topk实验报告.md`）
- 生成时自动去重：批内 + 已知名（模型同目录有 `clean.csv` 时）
- 三通道接口：命令行 / Python API / Node.js（JSON-RPC over stdio）
- 可打包为单文件 exe（含模型，免 Python 环境）

## 快速开始

```bash
# Python 环境（3.10+，需要 torch CPU 版）
pip install -e .
genname generate --gender 女 --count 10
```

```js
// Node.js（npm/ 目录）
npm install
const { GenName } = require("genname");
const tool = new GenName();
const names = await tool.generate({ gender: "男", count: 5, temp: 1.2, topk: 50 });
await tool.close();
```

## 命令行

```
genname generate [--gender 男|女|male|female|m|f] [--count N] [--temp 1.2] [--topk 50] [--seed N] [--given-len 2] [--top-surnames 100] [--json]
genname info [--json]
genname serve-stdio [--model path]   # JSON-RPC over stdio，供其他语言调用
```

`--json` 输出适合子进程直接解析。模型加载约 1~2 秒，`serve-stdio` 长驻进程后每次调用毫秒级。

## Python API

```python
from genname import GenName

tool = GenName.load("name_model.pt")
names = tool.generate(gender="女", count=20, temp=1.2, topk=50)
```

## Node.js（npm/）

底层协议为 JSON-RPC over stdio：`GenName` 懒启动 Python 子进程，逐行交换 JSON。
需要系统 Python 3.10+ 且已安装 torch（可通过 `GENNAME_PYTHON` 指定解释器）。

```bash
npm run sync   # 将 genname/ 与模型同步到 npm/python/（打包前执行）
npm test
```

## 打包 exe

```bash
python -m venv venv
venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/Scripts/pip install pyinstaller
venv/Scripts/pyinstaller --onefile --name genname --add-data "name_model.pt;." entry.py
# 产物 dist/genname.exe（约 150MB，含 torch 与模型）
```

exe 支持全部子命令，且可被任何语言以子进程方式调用（`genname.exe serve-stdio`）。

## 训练自己的模型

仓库**不包含训练数据**（版权原因），你需要自行准备姓名数据：

```bash
# 1. 数据格式：姓名,省份,性别（如 raw.csv），省份可留空
python clean_data.py        # 清洗：剔未知性别、复姓切分、双姓拼接采名、剔除长名
python train_name_model.py  # 训练，产物 name_model.pt（自动归档到 checkpoints/）
```

清洗规则：性别 ∈ {男,女}；单姓 2~3 字 / 复姓 3~4 字；双姓拼接 4 字名仅取后两字；其余剔除。

## 目录结构

```
genname/           # Python 包（模型定义 / 采样 / CLI / RPC）
npm/               # Node.js 包装（JSON-RPC over stdio）
train_name_model.py # 训练脚本
clean_data.py       # 数据清洗脚本
benchmark_topk.py   # top-k 梯度基准（输出报告 + 原始数据）
stress_test.py      # 万量级生成压测
entry.py            # PyInstaller 入口
```

## License

MIT
