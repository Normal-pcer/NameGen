# GenName

基于字符级 GRU 小模型的真实风格中文姓名生成工具。给定性别，批量生成自然、大概率不重样的名字。

模型仅 ~55 万参数，CPU 秒级推理，无 GPU 依赖。

## 特性

- 姓氏按真实频次分布采样（含复姓），名字由 GRU 生成，性别条件控制
- top-k + 温度采样，默认参数经梯度实验调优（见 `topk实验报告.md`）
- 生成时自动去重：批内 + 已知名（模型同目录有 `clean.csv` 时）
- 三通道接口：命令行 / Python API / Node.js（JSON-RPC over stdio）
- 纯静态网页版：ONNX 导出 + onnxruntime-web，推理在浏览器内完成，可托管 GitHub Pages
- 网页版附「名字流行度打分」：GRU 似然 → 单调映射到 0~100，附双性别置信度，样本外名字同样有效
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

## 网页版（web/，纯静态）

模型导出为单步 ONNX 图，前端用 onnxruntime-web（WASM）执行自回归采样，
采样逻辑与 Python 版一致（top-k + 温度 + 姓氏频次采样 + 批内去重）。无任何后端依赖。

```bash
# 1. （重新）生成网页资源
#    export_web_model.py        -> web/assets/{model.onnx, vocab.json, surnames.json, meta.json}
#    export_score_calibration.py -> web/assets/calibration.json（打分校准参数）
pip install onnx onnxruntime
python export_web_model.py
python export_score_calibration.py

# 2. 本地预览（需 http 服务，直接双击 index.html 会因 fetch 限制失败）
python -m http.server 8000 -d web
# 浏览器打开 http://127.0.0.1:8000
```

打分说明：姓氏仅用于切分（复姓表见 `genname/surnames.py`），不参与分析；
分数 `= A - B × 平均NLL`，在 clean.csv 全量行上校准使绝大多数落在 0~100，
单调但无绝对语义；性别置信度由两性别似然 softmax 得到（语料内自评约 87%）。
分数对样本外的名字同样有效——由模型泛化，不依赖词表查表。

页面结构：`index.html` 为生成页，`rate.html` 为独立打分页。打分页支持 URL 参数：

- `?corpus=影视明星`——仅改文案主题（标题/提示语），底层仍是同一语料模型
- `?assets=celeb`——换用其他语料模型（目录 `web/assets-celeb/`，需含
  model.onnx / vocab.json / meta.json / calibration.json）。对另一份姓名数据
  执行 `export_web_model.py --out web/assets-celeb` 与
  `export_score_calibration.py --model ... --csv ... --out web/assets-celeb`
  即可获得真正意义上的「多像某群体」

两个页面的基础结构加载完成后，模型权重等大文件以流式下载并显示进度条。

部署到 GitHub Pages：仓库已含 `.github/workflows/pages.yml`，push 到 `main` 后在
Settings → Pages 中将 Source 设为 **GitHub Actions** 即可自动发布 `web/`。
也可把任意静态托管指向 `web/` 目录（Netlify / Vercel / 对象存储均可）。

说明：
- 运行时从 jsdelivr CDN 引入（wasm 已内联进单个 mjs），如需完全离线可将
  `node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs` 一并放入 web/ 并修改
  `app.js` 顶部 `ORT_URL`
- 权重为 fp32 约 3.7MB，首次加载后由浏览器缓存；如需进一步压缩可用 ONNX int8 量化
- 网页版仅批内去重，不含 `clean.csv` 历史名库（避免分发训练数据）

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
genname/            # Python 包（模型定义 / 采样 / CLI / RPC）
npm/                # Node.js 包装（JSON-RPC over stdio）
web/                # 纯静态网页版（index.html + app.js + assets/）
export_web_model.py # 将 name_model.pt 导出为网页资源（ONNX + JSON）
export_score_calibration.py # 打分校准：似然→分数映射参数 + 性别识别评估
train_name_model.py # 训练脚本
clean_data.py       # 数据清洗脚本
benchmark_topk.py   # top-k 梯度基准（输出报告 + 原始数据）
stress_test.py      # 万量级生成压测
entry.py            # PyInstaller 入口
```

## License

MIT
