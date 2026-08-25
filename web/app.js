/*
 * GenName 网页版 —— 浏览器端推理。
 *
 * 模型：web/assets/model.onnx（单步 GRU 图，x/g/h -> logits/h_new）
 * 采样逻辑与 genname/tool.py 保持一致：温度缩放 -> EOS 屏蔽（双字名模式）->
 * top-k 截断 -> softmax -> 多项式采样；姓氏按频次加权采样，批内去重。
 *
 * 运行时：onnxruntime-web（WASM 后端，wasm 已内联进 js，无需额外配置）。
 * 如需切换 CDN，改 ORT_URL 与 ASSETS 前缀即可。
 */

const ORT_URL =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.29.0/dist/ort.wasm.bundle.min.mjs";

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
  rateInput: $("rateInput"),
  rateBtn: $("rateBtn"),
  rateResult: $("rateResult"),
  rateStatus: $("rateStatus"),
  scoreNum: $("scoreNum"),
  scoreBand: $("scoreBand"),
  barM: $("barM"),
  barF: $("barF"),
  pctM: $("pctM"),
  pctF: $("pctF"),
};

const state = {
  ort: null,
  session: null,
  vocab: null,
  surnames: null,
  meta: null,
  calibration: null,
  charIndex: null,
  running: false,
};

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
for (const group of [els.gender, els.lenMode, els.scope]) {
  group.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    group.querySelectorAll("button").forEach((b) => b.classList.remove("on"));
    btn.classList.add("on");
    if (group === els.scope) surnameCache.clear();
  });
}

/* ---------- 资源加载 ---------- */

async function fetchJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

async function loadAll() {
  setStatus("正在加载模型与词表…");
  const ort = await import(/* @vite-ignore */ ORT_URL);
  ort.env.logLevel = "error";
  state.ort = ort;

  const [meta, vocab, surnames, calibration] = await Promise.all([
    fetchJson("assets/meta.json"),
    fetchJson("assets/vocab.json"),
    fetchJson("assets/surnames.json"),
    fetchJson("assets/calibration.json"),
  ]);
  state.meta = meta;
  state.vocab = vocab.chars;
  state.surnames = surnames.surnames;
  state.calibration = calibration;
  state.charIndex = new Map(vocab.chars.map((c, i) => [c, i]));

  setStatus("正在初始化推理会话…");
  state.session = await ort.InferenceSession.create("assets/model.onnx", {
    executionProviders: ["wasm"],
  });

  const nParams = meta.vocab_size * (meta.embed + 1) +
    3 * (meta.hidden * (meta.embed * 2 + meta.hidden + 2));
  setStatus(
    `模型已就绪 · 词表 ${meta.vocab_size} 字 · 姓氏 ${state.surnames.length} 个 · ` +
      `参数约 ${(nParams / 1e4).toFixed(0)} 万`,
    "ok"
  );
  els.generate.disabled = false;
  els.generate.textContent = "生 成";
  els.rateBtn.disabled = false;
}

/* ---------- 采样（对齐 tool.py） ---------- */

const surnameCache = new Map();

function surnameTable(limit) {
  const key = String(limit);
  if (surnameCache.has(key)) return surnameCache.get(key);
  const pool = limit
    ? [...state.surnames].sort((a, b) => b[1] - a[1]).slice(0, limit)
    : state.surnames;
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

async function stepModel(gid, x, hBuf) {
  const { Tensor } = state.ort;
  const feeds = {
    x: new Tensor("int64", BigInt64Array.from([BigInt(x)]), [1, 1]),
    g: new Tensor("int64", BigInt64Array.from([BigInt(gid)]), [1]),
    h: new Tensor("float32", hBuf, [1, 1, state.meta.hidden]),
  };
  return state.session.run(feeds);
}

/**
 * 生成一个名（不含姓氏）。
 * fixedLen=2 时完全复刻 tool.py 的 given_len=2 行为：屏蔽 EOS、恰好输出 2 字；
 * fixedLen=null 时允许提前结束（自动 1~2 字）。
 */
async function sampleGiven(gid, opts, rand) {
  const V = state.meta.vocab_size;
  const H = state.meta.hidden;
  const { eosId, bosId } = state.meta;

  let hBuf = new Float32Array(H);
  let cur = bosId;
  const chars = [];
  const maxSteps = opts.fixedLen ?? 2;

  for (let i = 0; i < maxSteps; i++) {
    if (opts.fixedLen != null && chars.length >= opts.fixedLen) break;

    const out = await stepModel(gid, cur, hBuf);
    hBuf = out.h_new.data; // 新隐状态（Float32Array）
    const logits = out.logits.data.slice(); // [1,1,V]

    for (let j = 0; j < V; j++) logits[j] /= opts.temp;
    if (opts.fixedLen != null) logits[eosId] = -Infinity;

    // top-k 截断：严格小于第 k 大值的置 -Inf（与 torch.topk + '<' 一致）
    const k = Math.min(opts.topk, V);
    const sorted = Array.from(logits).sort((a, b) => b - a);
    const thr = sorted[k - 1];
    for (let j = 0; j < V; j++) if (logits[j] < thr) logits[j] = -Infinity;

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
    chars.push(state.vocab[idx]);
    cur = idx;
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
  if (!state.session || state.running) return;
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
      const given = await sampleGiven(
        p.gid,
        { temp: p.temp, topk: p.topk, fixedLen: p.fixedLen },
        p.rand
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

/* ---------- 名字流行度打分 ---------- */

function splitName(raw) {
  const s = raw.trim();
  if (!/^[\u4e00-\u9fff]{2,4}$/.test(s)) return { error: "请输入 2~4 个汉字" };
  const compound = state.calibration.compoundSurnames.find(
    (c) => s.startsWith(c) && s.length > c.length
  );
  const surname = compound ?? s[0];
  const given = s.slice(surname.length);
  const oov = [...given].filter((ch) => !state.charIndex.has(ch));
  if (oov.length)
    return { error: `用字「${oov.join("」「")}」不在训练词表中，无法评估` };
  return { surname, given };
}

/** 给定名在指定性别下的总对数似然与平均 NLL（教师强制，含 EOS 步）。 */
async function totalLogProb(given, gid) {
  const H = state.meta.hidden;
  const ids = [...given].map((ch) => state.charIndex.get(ch));
  let hBuf = new Float32Array(H);
  let cur = state.meta.bos_id;
  let total = 0;

  for (const nxt of [...ids, state.meta.eos_id]) {
    const out = await stepModel(gid, cur, hBuf);
    const logits = out.logits.data;
    let maxL = -Infinity;
    for (let j = 0; j < logits.length; j++) if (logits[j] > maxL) maxL = logits[j];
    // 目标字符的 log_softmax：logp(t) = logit[t] - max - log(Σ exp(logit-max))
    let z = 0;
    for (let j = 0; j < logits.length; j++) z += Math.exp(logits[j] - maxL);
    total += logits[nxt] - maxL - Math.log(z);
    hBuf = out.h_new.data;
    cur = nxt;
  }
  return { total, avgNll: -total / (ids.length + 1) };
}

function scoreBand(score) {
  if (score >= 80) return ["大众流行", "用字组合高度贴合语料主流"];
  if (score >= 60) return ["偏流行", "比较常见的风格"];
  if (score >= 40) return ["均衡区间", "常见与独特之间"];
  if (score >= 20) return ["偏独特", "相对少见的组合方式"];
  return ["独特少见", "语料中罕见的风格"];
}

async function rateName() {
  if (!state.session || state.running) return;
  const { surname, given, error } = splitName(els.rateInput.value);
  els.rateStatus.className = "status";
  if (error) {
    els.rateResult.hidden = true;
    els.rateStatus.textContent = error;
    return;
  }

  state.running = true;
  els.rateBtn.disabled = true;
  try {
    const [m, f] = await Promise.all([totalLogProb(given, 0), totalLogProb(given, 1)]);
    const score = Math.max(0, Math.round(state.calibration.A - state.calibration.B * m.avgNll));
    // P(g|name) ∝ P(name|g)，均匀先验；softmax 前减最大值防溢出
    const mx = Math.max(m.total, f.total);
    const pM = Math.exp(m.total - mx) / (Math.exp(m.total - mx) + Math.exp(f.total - mx));

    els.rateResult.hidden = false;
    els.rateStatus.textContent = `姓氏「${surname}」不参与打分 · 仅评估名字「${given}」`;
    animateScore(score);
    const [band, desc] = scoreBand(score);
    els.scoreBand.innerHTML = `${band}<small>${desc}</small>`;
    requestAnimationFrame(() => {
      els.barM.style.width = (pM * 100).toFixed(1) + "%";
      els.barF.style.width = ((1 - pM) * 100).toFixed(1) + "%";
      els.pctM.value = (pM * 100).toFixed(0) + "%";
      els.pctF.value = ((1 - pM) * 100).toFixed(0) + "%";
    });
  } catch (err) {
    console.error(err);
    els.rateStatus.textContent = `评估失败：${err.message}`;
  } finally {
    state.running = false;
    els.rateBtn.disabled = false;
  }
}

function animateScore(target) {
  const start = performance.now();
  const from = 0;
  const dur = 600;
  function tick(now) {
    const t = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - t, 3);
    els.scoreNum.textContent = Math.round(from + (target - from) * eased);
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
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
els.rateBtn.addEventListener("click", rateName);
els.rateInput.addEventListener("keydown", (ev) => ev.key === "Enter" && rateName());

loadAll().catch((err) => {
  console.error(err);
  setStatus(`初始化失败：${err.message}（请通过 http 服务访问，勿直接打开文件）`, "err");
  els.generate.textContent = "不可用";
});
