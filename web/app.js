/*
 * GenName 网页版 —— 名字生成页。
 *
 * 模型：web/assets(-pinyin)/model.onnx（单步 GRU 图；v1: x/g/h -> logits/h_new，v2: 另含拼音通道+gp）
 * 采样逻辑与 genname/tool.py 保持一致：温度缩放 -> EOS 屏蔽（双字名模式）->
 * top-k 截断 -> softmax -> 多项式采样；姓氏按频次加权采样，批内去重。
 *
 * 打分功能在独立的 rate.html（支持 ?corpus= 自定义主题文案）。
 */

import { loadCore, makeStepper, clearModelCache } from "./core.js";

const $ = (id) => document.getElementById(id);
const els = {
  gender: $("gender"),
  lenMode: $("lenMode"),
  scope: $("surnameScope"),
  count: $("count"),
  temp: $("temp"),
  tempVal: $("tempVal"),
  topk: $("topk"),
  topkVal: $("topkVal"),
  seed: $("seed"),
  generate: $("generate"),
  copyAll: $("copyAll"),
  results: $("results"),
  emptyHint: $("emptyHint"),
  status: $("status"),
  toast: $("toast"),
  loadwrap: $("loadwrap"),
  loadfill: $("loadfill"),
  modelVer: $("modelVer"),
  avoidTone: $("avoidTone"),
};

const MODEL_DIRS = { v1: "assets", pinyin: "assets-pinyin" };

const state = {
  core: null,
  step: null,
  running: false,
  assets: "assets-pinyin",   // 当前模型资源目录：assets(v1) / assets-pinyin(v2，默认)
};

// 加载序号：并发/快速切换时，只有最新一次加载生效，避免旧请求覆盖新状态。
let loadSeq = 0;

/* ---------- 工具 ---------- */

function mulberry32(seedU32) {
  let a = seedU32 >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRng(seedText) {
  let seed;
  if (seedText && /^\d+$/.test(seedText.trim())) {
    seed = Number(seedText.trim()) >>> 0;
  } else if (seedText && seedText.trim()) {
    seed = 2166136261;
    for (const ch of seedText.trim())
      seed = Math.imul(seed ^ ch.codePointAt(0), 16777619) >>> 0;
  } else {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    seed = buf[0];
  }
  return { rand: mulberry32(seed), seed };
}

function setStatus(msg, cls = "") {
  els.status.textContent = msg;
  els.status.className = `status ${cls}`.trim();
}

// 声调查询与“避免同调连读”约束：禁止把序列延展成连续三个相同声调（覆盖全二声/全一声等蹩嘴情况）。
function toneOf(ch) {
  return state.core.tones.get(ch) ?? 0;
}
function forbidThreeSameTone(logits, V, runningTones) {
  if (!els.avoidTone.checked) return;
  const n = runningTones.length;
  if (n < 2) return;
  const a = runningTones[n - 1];
  const b = runningTones[n - 2];
  if (a !== 0 && a === b) {
    for (let j = 0; j < V; j++) {
      if (toneOf(state.core.vocab[j]) === a) logits[j] = -Infinity;
    }
  }
}

let toastTimer = null;
function toast(msg) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (els.toast.hidden = true), 1600);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  toast(`已复制「${text.length > 12 ? text.slice(0, 12) + "…" : text}」`);
}

/* ---------- 分段按钮 ---------- */

function segmented(el) {
  return {
    get value() {
      return el.querySelector(".on").dataset.v;
    },
  };
}
for (const group of [els.gender, els.lenMode, els.scope, els.modelVer]) {
  group.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    group.querySelectorAll("button").forEach((b) => b.classList.remove("on"));
    btn.classList.add("on");
    if (group === els.scope) surnameCache.clear();
    if (group === els.modelVer) {
      const dir = MODEL_DIRS[btn.dataset.v] ?? "assets";
      if (dir !== state.assets) {
        state.assets = dir;
        els.results.innerHTML = "";
        els.emptyHint.classList.remove("hide");
        els.copyAll.hidden = true;
const cacheRefresh = document.getElementById("cacheRefresh");
if (cacheRefresh) {
  cacheRefresh.addEventListener("click", async (ev) => {
    ev.preventDefault();
    await clearModelCache();
  });
}

loadAll();
      }
    }
  });
}

/* ---------- 资源加载 ---------- */

function onFileProgress(name, received, total) {
  const mb = (n) => (n / 1048576).toFixed(1) + " MB";
  if (total > 0) {
    const pct = Math.min(99, (received / total) * 100);
    els.loadfill.style.width = pct + "%";
    els.loadfill.classList.remove("indeterminate");
    setStatus(`正在加载 ${name} ${pct.toFixed(0)}%（${mb(received)} / ${mb(total)}）`);
  } else {
    els.loadfill.style.width = "100%";
    els.loadfill.classList.add("indeterminate");
    setStatus(`正在加载 ${name} ${mb(received)}`);
  }
}

async function loadAll() {
  const my = ++loadSeq;
  try {
    state.core = await loadCore({
      assets: state.assets,
      onStage: setStatus,
      onProgress: onFileProgress,
    });
    if (my !== loadSeq) return;
    state.step = makeStepper(state.core);

    els.loadfill.style.width = "100%";
    els.loadfill.classList.remove("indeterminate");
    setTimeout(() => (els.loadwrap.hidden = true), 400);

    const { meta, surnames } = state.core;
    const nParams =
      meta.vocab_size * (meta.embed + 1) +
      3 * meta.hidden * (meta.embed * 2 + meta.hidden + 2);
    setStatus(
      `模型已就绪 · 词表 ${meta.vocab_size} 字 · 姓氏 ${surnames.length} 个 · ` +
        `参数约 ${(nParams / 1e4).toFixed(0)} 万`,
      "ok"
    );
    els.generate.disabled = false;
    els.generate.textContent = "生 成";
  } catch (err) {
    if (my !== loadSeq) return;
    console.error(err);
    setStatus(`初始化失败：${err.message}（请通过 http 服务访问，勿直接打开文件）`, "err");
    els.loadfill.classList.remove("indeterminate");
    els.loadfill.style.width = "0";
    els.generate.textContent = "不可用";
  }
}

/* ---------- 采样（对齐 tool.py） ---------- */

const surnameCache = new Map();

function surnameTable(limit) {
  const key = String(limit);
  if (surnameCache.has(key)) return surnameCache.get(key);
  const pool = limit
    ? [...state.core.surnames].sort((a, b) => b[1] - a[1]).slice(0, limit)
    : state.core.surnames;
  const total = pool.reduce((s, [, c]) => s + c, 0);
  const table = { pool, total };
  surnameCache.set(key, table);
  return table;
}

function pickSurname(rand, limit) {
  const { pool, total } = surnameTable(limit);
  let r = rand() * total;
  for (const [name, count] of pool) {
    r -= count;
    if (r <= 0) return name;
  }
  return pool[pool.length - 1][0];
}

/**
 * 生成一个名（不含姓氏）。
 * fixedLen=2 时完全复刻 tool.py 的 given_len=2 行为：屏蔽 EOS、恰好输出 2 字；
 * fixedLen=null 时允许提前结束（自动 1~2 字）。
 * surname 仅用于“避免同调连读”约束的初始化（把姓氏声调计入连读序列）。
 */
async function sampleGiven(gid, opts, rand, surname) {
  const V = state.core.meta.vocab_size;
  const H = state.core.meta.hidden;
  const { eos_id: eosId, bos_id: bosId } = state.core.meta;

  let hBuf = new Float32Array(H);
  let cur = bosId;
  const chars = [];
  const maxSteps = opts.fixedLen ?? 2;
  const runningTones = surname ? [...surname].map(toneOf) : [];

  for (let i = 0; i < maxSteps; i++) {
    if (opts.fixedLen != null && chars.length >= opts.fixedLen) break;

    const out = await state.step(gid, cur, hBuf);
    hBuf = out.h_new.data; // 新隐状态（Float32Array）
    const logits = out.logits.data.slice(); // [1,1,V]

    for (let j = 0; j < V; j++) logits[j] /= opts.temp;
    if (opts.fixedLen != null) logits[eosId] = -Infinity;

    // top-k 截断：严格小于第 k 大值的置 -Inf（与 torch.topk + '<' 一致）
    const k = Math.min(opts.topk, V);
    const sorted = Array.from(logits).sort((a, b) => b - a);
    const thr = sorted[k - 1];
    for (let j = 0; j < V; j++) if (logits[j] < thr) logits[j] = -Infinity;

    forbidThreeSameTone(logits, V, runningTones);

    // softmax + 多项式采样
    let maxL = -Infinity;
    for (let j = 0; j < V; j++) if (logits[j] > maxL) maxL = logits[j];
    let sum = 0;
    const probs = new Float64Array(V);
    for (let j = 0; j < V; j++) {
      if (logits[j] === -Infinity) continue;
      probs[j] = Math.exp(logits[j] - maxL);
      sum += probs[j];
    }
    let r = rand() * sum;
    let idx = V - 1;
    for (let j = 0; j < V; j++) {
      r -= probs[j];
      if (r <= 0) { idx = j; break; }
    }

    if (idx === eosId) break;
    const ch = state.core.vocab[idx];
    chars.push(ch);
    runningTones.push(toneOf(ch));
    cur = idx;
  }
  return chars.join("");
}

/**
 * 拼音增强版：guided 生成。姓氏按频次采样后作上下文（gp=0）喂入，
 * 再自回归续写名；每步把「真实读音」经 pinyin_table 喂回模型（px/pt/pd），
 * 唤醒训练到的音律建模；gp = 已生成的名用字数（0=姓字上下文,1=第1名用字...）。
 */
async function sampleGivenPinyin(gid, opts, rand, surname) {
  const V = state.core.meta.vocab_size;
  const H = state.core.meta.hidden;
  const { eos_id: eosId } = state.core.meta;

  const phonOf = (ch) => state.core.pinyinTable?.get(ch) || [0, 0, 0.0];
  let hBuf = new Float32Array(H);
  let lastIdx = state.core.meta.bos_id;
  const runningTones = [...surname].map(toneOf);
  for (const c of surname) {
    if (!state.core.charIndex.has(c)) continue;
    const ci = state.core.charIndex.get(c);
    const [sy, to, d] = phonOf(c);
    const out = await state.step(gid, ci, hBuf, sy, to, d, 0);
    hBuf = out.h_new.data;
    lastIdx = ci;
  }

  const chars = [];
  const maxSteps = opts.fixedLen ?? 2;
  for (let i = 0; i < maxSteps; i++) {
    if (opts.fixedLen != null && chars.length >= opts.fixedLen) break;
    const [sy, to, d] = phonOf(state.core.vocab[lastIdx]);
    const out = await state.step(gid, lastIdx, hBuf, sy, to, d, chars.length);
    hBuf = out.h_new.data;
    const logits = out.logits.data.slice();

    for (let j = 0; j < V; j++) logits[j] /= opts.temp;
    if (opts.fixedLen != null) logits[eosId] = -Infinity;

    const k = Math.min(opts.topk, V);
    const sorted = Array.from(logits).sort((a, b) => b - a);
    const thr = sorted[k - 1];
    for (let j = 0; j < V; j++) if (logits[j] < thr) logits[j] = -Infinity;

    forbidThreeSameTone(logits, V, runningTones);

    let maxL = -Infinity;
    for (let j = 0; j < V; j++) if (logits[j] > maxL) maxL = logits[j];
    let sum = 0;
    const probs = new Float64Array(V);
    for (let j = 0; j < V; j++) {
      if (logits[j] === -Infinity) continue;
      probs[j] = Math.exp(logits[j] - maxL);
      sum += probs[j];
    }
    let r = rand() * sum;
    let idx = V - 1;
    for (let j = 0; j < V; j++) {
      r -= probs[j];
      if (r <= 0) { idx = j; break; }
    }
    if (idx === eosId) break;
    const ch = state.core.vocab[idx];
    chars.push(ch);
    runningTones.push(toneOf(ch));
    lastIdx = idx;
  }
  return chars.join("");
}

/* ---------- 生成流程 ---------- */

function readParams() {
  const count = Math.max(1, Math.min(200, parseInt(els.count.value, 10) || 20));
  const temp = parseFloat(els.temp.value);
  const topk = parseInt(els.topk.value, 10);
  const fixedLen = segmented(els.lenMode).value === "fixed2" ? 2 : null;
  const scopeLimit = parseInt(segmented(els.scope).value, 10);
  const gid = segmented(els.gender).value === "男" ? 0 : 1;
  const rng = makeRng(els.seed.value);
  return { count, temp, topk, fixedLen, scopeLimit, gid, ...rng };
}

async function generate() {
  if (!state.core || state.running) return;
  state.running = true;
  els.generate.disabled = true;
  els.generate.textContent = "生成中…";
  els.results.innerHTML = "";
  els.emptyHint.classList.add("hide");
  els.copyAll.hidden = true;

  const p = readParams();
  const seen = new Set();
  const names = [];
  const maxAttempts = p.count * 250;
  const t0 = performance.now();
  let attempts = 0;

  try {
    while (names.length < p.count && attempts < maxAttempts) {
      attempts++;
      const surname = pickSurname(p.rand, p.scopeLimit);
      const given = state.core.meta.kind === "pinyin"
        ? await sampleGivenPinyin(
            p.gid,
            { temp: p.temp, topk: p.topk, fixedLen: p.fixedLen },
            p.rand,
            surname
          )
        : await sampleGiven(
            p.gid,
            { temp: p.temp, topk: p.topk, fixedLen: p.fixedLen },
            p.rand,
            surname
          );
      const full = surname + given;
      if (!full || seen.has(full)) continue;
      seen.add(full);
      names.push(full);

      const li = document.createElement("li");
      li.textContent = full;
      li.title = "点击复制";
      li.addEventListener("click", () => copyText(full));
      els.results.appendChild(li);
      setStatus(`已生成 ${names.length}/${p.count} …`);
    }

    const ms = performance.now() - t0;
    if (names.length === 0) {
      setStatus("未能生成结果，请调整参数后重试", "err");
    } else {
      setStatus(
        `${names.length} 个名字 · ${ms.toFixed(0)} ms · 种子 ${p.seed}` +
          (attempts > names.length ? `（去重跳过 ${attempts - names.length} 次）` : ""),
        "ok"
      );
      els.copyAll.hidden = false;
    }
  } catch (err) {
    console.error(err);
    setStatus(`生成失败：${err.message}`, "err");
  } finally {
    state.running = false;
    els.generate.disabled = false;
    els.generate.textContent = "再 来 一 批";
  }
}

/* ---------- 事件绑定 ---------- */

els.temp.addEventListener("input", () => (els.tempVal.value = (+els.temp.value).toFixed(2)));
els.topk.addEventListener("input", () => (els.topkVal.value = els.topk.value));
els.generate.addEventListener("click", generate);
els.copyAll.addEventListener("click", () => {
  const all = [...els.results.querySelectorAll("li")].map((li) => li.textContent);
  if (all.length) copyText(all.join("\n"));
});
els.seed.addEventListener("keydown", (ev) => ev.key === "Enter" && generate());

loadAll();
