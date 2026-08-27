/*
 * 共享核心：资源加载（含进度回调）与单步推理封装。
 *
 * 大文件（model.onnx）通过 fetch 流式读取以获得真实下载进度，
 * 再把 ArrayBuffer 交给 InferenceSession.create，避免二次请求。
 * 注意：若服务器开启 gzip/brotli，Content-Length 是压缩后大小，
 * 解码字节数可能超过它——进度按 min(99%, r/t) 显示直至完成。
 */

const ORT_URL =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.29.0/dist/ort.wasm.bundle.min.mjs";

// 按资源目录缓存已加载的“模型实例”（会话内复用，避免重复初始化）。
const coreCache = new Map();

// 分层缓存（惰性，按文件 URL 命中）：
//   1) 内存 memCache        —— 会话内瞬发，无进度
//   2) Cache Storage        —— 跨刷新持久，尽量不触发远端下载
//   3) 网络（带进度）       —— 仅在缓存缺失或显式刷新时
// 显式“刷新缓存”会清空 1)+2) 并强制一次性重下。
const CACHE_NAME = "genname-models-v1";
const memCache = new Map();

// 本次会话是否强制绕过缓存（由“刷新缓存”链接触发，reload 后仅生效一次）。
const FORCE_BUST = (() => {
  try {
    const v = sessionStorage.getItem("genname-nocache") === "1";
    if (v) sessionStorage.removeItem("genname-nocache");
    return v;
  } catch {
    return false;
  }
})();

function appendBust(path) {
  return `${path}?_=${Date.now()}`;
}

async function readWithProgress(res, onProgress) {
  const total = +res.headers.get("Content-Length") || 0;
  if (!res.body) {
    const buf = await res.arrayBuffer();
    onProgress?.(buf.byteLength, total);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress?.(received, total);
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    buf.set(c, off);
    off += c.length;
  }
  return buf.buffer;
}

async function fetchAsset(path, onProgress) {
  if (!FORCE_BUST && memCache.has(path)) return memCache.get(path);

  const canCacheStorage = typeof caches !== "undefined";
  const url = FORCE_BUST ? appendBust(path) : path;

  if (canCacheStorage) {
    const cache = await caches.open(CACHE_NAME);
    if (!FORCE_BUST) {
      const hit = await cache.match(path);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        memCache.set(path, buf);
        return buf;
      }
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    const buf = await readWithProgress(res, onProgress);
    try {
      await cache.put(path, new Response(buf, { headers: res.headers }));
    } catch {
      /* 缓存写入失败不影响本次加载 */
    }
    const u8 = new Uint8Array(buf);
    memCache.set(path, u8);
    return u8;
  }

  // 回退：直接 fetch（依赖浏览器 HTTP 缓存）；强制刷新靠 url 上的 _= 戳命中新请求。
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  const buf = await readWithProgress(res, onProgress);
  const u8 = new Uint8Array(buf);
  memCache.set(path, u8);
  return u8;
}

/**
 * 加载模型相关静态资源。
 *   assets          资源目录前缀（默认 "assets"，可传其他语料目录）
 *   withSurnames    是否加载姓氏分布（打分页不需要）
 *   withCalibration 是否加载打分校准参数（生成页不需要）
 *   onStage(msg)    阶段文案
 *   onProgress(name, received, total) 当前文件字节进度
 */
export async function loadCore({
  assets = "assets",
  withSurnames = true,
  withCalibration = false,
  onStage,
  onProgress,
}) {
  if (coreCache.has(assets)) return coreCache.get(assets);

  const stage = (m) => onStage?.(m);

  stage("正在加载推理运行时…");
  const ort = await import(/* @vite-ignore */ ORT_URL);
  ort.env.logLevel = "error";

  const wanted = ["meta.json", "vocab.json"];
  if (withSurnames) wanted.push("surnames.json");
  if (withCalibration) wanted.push("calibration.json");

  const jsons = {};
  for (const name of wanted) {
    stage(`正在加载 ${name}`);
    const buf = await fetchAsset(
      `${assets}/${name}`,
      (r, t) => onProgress?.(name, r, t)
    );
    jsons[name] = JSON.parse(new TextDecoder("utf-8").decode(buf));
  }

  stage("正在下载模型权重…");
  const modelBuf = await fetchAsset(
    `${assets}/model.onnx`,
    (r, t) => onProgress?.("model.onnx", r, t)
  );

  stage("正在初始化推理会话…");
  const session = await ort.InferenceSession.create(modelBuf, {
    executionProviders: ["wasm"],
  });

  const core = {
    ort,
    session,
    meta: jsons["meta.json"],
    vocab: jsons["vocab.json"].chars,
    surnames: jsons["surnames.json"]?.surnames ?? null,
    calibration: jsons["calibration.json"] ?? null,
    charIndex: new Map(jsons["vocab.json"].chars.map((c, i) => [c, i])),
  };

  coreCache.set(assets, core);
  return core;
}

/**
 * 显式刷新缓存：清空内存与 Cache Storage 中的全部模型文件，
 * 并标记本次 reload 强制绕过缓存一次性重新下载（用于模型文件更新后）。
 */
export async function clearModelCache() {
  try {
    if (typeof caches !== "undefined") await caches.delete(CACHE_NAME);
  } catch {
    /* 忽略 */
  }
  memCache.clear();
  coreCache.clear();
  try {
    sessionStorage.setItem("genname-nocache", "1");
  } catch {
    /* 忽略 */
  }
  location.reload();
}

/** 单步推理封装，按 meta.kind 自动选择签名。
 *  v1:            step(gid, x, hBuf)                          -> logits + h_new
 *  pinyin:        step(gid, x, hBuf, px, pt, pd, gp)          -> logits + h_new
 *                 （v2 推理时 px/pt/pd 全 0，gp = 已输入名用字数）
 *  pinyin-v2_1:   step(gid, x, hBuf, px, pt, pd, gp)          -> logits + syl + tone + h_new
 *                 （v2.1 推理时拼音由模型自预测：px/pt 来自上一步辅头，pd=1）
 */
export function makeStepper(core) {
  const { Tensor } = core.ort;
  const H = core.meta.hidden;

  if (core.meta.kind === "pinyin" || core.meta.kind === "pinyin-v2_1") {
    return function step(gid, x, hBuf, px = 0, pt = 0, pd = 0.0, gp = 0) {
      return core.session.run({
        x: new Tensor("int64", BigInt64Array.from([BigInt(x)]), [1, 1]),
        g: new Tensor("int64", BigInt64Array.from([BigInt(gid)]), [1]),
        px: new Tensor("int64", BigInt64Array.from([BigInt(px)]), [1, 1]),
        pt: new Tensor("int64", BigInt64Array.from([BigInt(pt)]), [1, 1]),
        pd: new Tensor("float32", Float32Array.from([pd]), [1, 1]),
        gp: new Tensor("int64", BigInt64Array.from([BigInt(gp)]), [1, 1]),
        h: new Tensor("float32", hBuf, [1, 1, H]),
      });
    };
  }

  return function step(gid, x, hBuf) {
    return core.session.run({
      x: new Tensor("int64", BigInt64Array.from([BigInt(x)]), [1, 1]),
      g: new Tensor("int64", BigInt64Array.from([BigInt(gid)]), [1]),
      h: new Tensor("float32", hBuf, [1, 1, H]),
    });
  };
}

/** 取一维概率数组的 argmax（用于 v2.1 自预测拼音辅头）。 */
export function argmax(arr) {
  let best = 0;
  let bv = arr[0];
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > bv) {
      bv = arr[i];
      best = i;
    }
  }
  return best;
}
