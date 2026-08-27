/*
 * 名字打分页（独立于生成页）。
 *
 * URL 参数：
 *   ?corpus=word   仅改文案主题（标题/提示语），底层仍是同一语料模型
 *   ?assets=assets-xxx 换用其他语料导出目录（需含 model.onnx / vocab.json /
 *                      meta.json / calibration.json，可用 export 脚本对
 *                      其他数据集产出），实现真正的“多像某群体”
 */

import { loadCore, makeStepper, clearModelCache, argmax } from "./core.js";

const $ = (id) => document.getElementById(id);
const els = {
  corpusName: $("corpusName"),
  rateInput: $("rateInput"),
  rateBtn: $("rateBtn"),
  rateResult: $("rateResult"),
  status: $("status"),
  scoreNum: $("scoreNum"),
  scoreBand: $("scoreBand"),
  barM: $("barM"),
  barF: $("barF"),
  pctM: $("pctM"),
  pctF: $("pctF"),
  fineprint: $("fineprint"),
  loadwrap: $("loadwrap"),
  loadfill: $("loadfill"),
  modelVer: $("modelVer"),
};

const state = { core: null, step: null, running: false, assets: "assets-pinyin" };
const MODEL_DIRS = { v1: "assets", pinyin: "assets-pinyin", "pinyin-v2_1": "assets-pinyin-v2_1" };
const PREFS_KEY = "genname:rate:prefs";

// 加载序号：并发/快速切换时，只有最新一次加载生效，避免旧请求覆盖新状态。
let loadSeq = 0;

/* ---------- URL 参数 ---------- */

function readParams() {
  const q = new URLSearchParams(location.search);
  const corpus = (q.get("corpus") || "训练集").trim().slice(0, 16) || "训练集";
  let assets = "assets-pinyin";
  const raw = (q.get("assets") || "").trim();
  if (/^[a-zA-Z0-9_-]+$/.test(raw)) {
    assets = `assets-${raw}`;
  } else {
    // 无 URL 覆盖时，默认沿用上次选择的模型版本
    try {
      const prefs = JSON.parse(localStorage.getItem(PREFS_KEY) || "null");
      if (prefs && prefs.modelVer && MODEL_DIRS[prefs.modelVer]) {
        assets = MODEL_DIRS[prefs.modelVer];
        const btn = els.modelVer.querySelector(`button[data-v="${prefs.modelVer}"]`);
        if (btn) {
          els.modelVer.querySelectorAll("button").forEach((b) => b.classList.remove("on"));
          btn.classList.add("on");
        }
      }
    } catch {
      /* 忽略 */
    }
  }
  return { corpus, assets };
}

function applyCorpus(name) {
  els.corpusName.textContent = name;
  document.title = `你的名字多像「${name}」· GenName`;
  els.fineprint.textContent =
    `分数是风格典型度的相对值：越高表示用字组合越贴近「${name}」的主流风格，越低越独特——` +
    "低分不等于名字不好；性别条为模型对两种性别的倾向置信度。";
}

/* ---------- 加载 ---------- */

function onFileProgress(fname, received, total) {
  const mb = (n) => (n / 1048576).toFixed(1) + " MB";
  if (total > 0) {
    const pct = Math.min(99, (received / total) * 100);
    els.loadfill.style.width = pct + "%";
    els.loadfill.classList.remove("indeterminate");
    els.status.textContent = `正在加载 ${fname} ${pct.toFixed(0)}%（${mb(received)} / ${mb(total)}）`;
  } else {
    els.loadfill.style.width = "100%";
    els.loadfill.classList.add("indeterminate");
    els.status.textContent = `正在加载 ${fname} ${mb(received)}`;
  }
}

async function loadAll() {
  const my = ++loadSeq;
  const { corpus, assets } = readParams();
  state.assets = assets;
  applyCorpus(corpus);
  try {
    state.core = await loadCore({
      assets,
      withSurnames: false,
      withCalibration: true,
      onStage: (m) => (els.status.textContent = m),
      onProgress: onFileProgress,
    });
    if (my !== loadSeq) return;
    state.step = makeStepper(state.core);

    els.loadfill.style.width = "100%";
    setTimeout(() => (els.loadwrap.hidden = true), 400);

    const acc = state.core.calibration.genderAccuracyInSample;
    els.status.textContent = `模型已就绪（性别倾向自评准确率约 ${(acc * 100).toFixed(0)}%）`;
    els.status.className = "status ok";
    els.rateBtn.disabled = false;
    els.rateBtn.textContent = "测 一 测";
  } catch (err) {
    if (my !== loadSeq) return;
    console.error(err);
    els.status.textContent = `初始化失败：${err.message}（自定义语料目录可能尚未导出）`;
    els.status.className = "status err";
    els.rateBtn.textContent = "不可用";
  }
}

/* ---------- 打分 ---------- */

function splitName(raw) {
  const s = raw.trim();
  if (!/^[\u4e00-\u9fff]{2,4}$/.test(s)) return { error: "请输入 2~4 个汉字" };
  const compound = state.core.calibration.compoundSurnames.find(
    (c) => s.startsWith(c) && s.length > c.length
  );
  const surname = compound ?? s[0];
  const given = s.slice(surname.length);
  const oov = [...given].filter((ch) => !state.core.charIndex.has(ch));
  if (oov.length)
    return { error: `用字「${oov.join("」「")}」不在训练词表中，无法评估` };
  return { surname, given };
}

/** v1：给定名在指定性别下的总对数似然与平均 NLL（教师强制，含 EOS 步）。 */
async function totalLogProb(given, gid) {
  const H = state.core.meta.hidden;
  const ids = [...given].map((ch) => state.core.charIndex.get(ch));
  let hBuf = new Float32Array(H);
  let cur = state.core.meta.bos_id;
  let total = 0;

  for (const nxt of [...ids, state.core.meta.eos_id]) {
    const out = await state.step(gid, cur, hBuf);
    const logits = out.logits.data;
    let maxL = -Infinity;
    for (let j = 0; j < logits.length; j++) if (logits[j] > maxL) maxL = logits[j];
    let z = 0;
    for (let j = 0; j < logits.length; j++) z += Math.exp(logits[j] - maxL);
    total += logits[nxt] - maxL - Math.log(z);
    hBuf = out.h_new.data;
    cur = nxt;
  }
  return { total, avgNll: -total / (ids.length + 1) };
}

/** 拼音版：对「带姓氏全名」算 NLL（table-free：拼音通道全 0，gp 按名用字位置）。 */
async function totalLogProbPinyin(full, surname, gid) {
  const H = state.core.meta.hidden;
  const ids = [...full].map((ch) => state.core.charIndex.get(ch));
  const sLen = surname.length;
  let hBuf = new Float32Array(H);
  let cur = state.core.meta.bos_id;
  let total = 0;

  const targets = [...ids, state.core.meta.eos_id];
  for (let p = 0; p < targets.length; p++) {
    const nxt = targets[p];
    let gp;
    if (p === 0) gp = 0;
    else {
      const i = p - 1; // 当前输入字在 full 中的下标
      gp = i < sLen ? 0 : Math.min(i - sLen + 1, 5);
    }
    const out = await state.step(gid, cur, hBuf, 0, 0, 0.0, gp);
    const logits = out.logits.data;
    let maxL = -Infinity;
    for (let j = 0; j < logits.length; j++) if (logits[j] > maxL) maxL = logits[j];
    let z = 0;
    for (let j = 0; j < logits.length; j++) z += Math.exp(logits[j] - maxL);
    total += logits[nxt] - maxL - Math.log(z);
    hBuf = out.h_new.data;
    cur = nxt;
  }
  return { total, avgNll: -total / (ids.length + 1) };
}

/** v2.1：对「名部分 + EOS」算 NLL（拼音上下文由模型自预测，零查表）。
 *  与 generate_v2_1.py 的 score() 完全对齐——排除姓自身 token，
 *  分数衡量「给定姓后、名的搭配/顺口度」，而非姓的稀有度。 */
async function totalLogProbPinyinV21(full, surname, gid) {
  const H = state.core.meta.hidden;
  const posMax = state.core.meta.pos_max;
  const sLen = surname.length;
  const ids = [...full].map((ch) => state.core.charIndex.get(ch));
  let hBuf = new Float32Array(H);
  let out = await state.step(gid, state.core.meta.bos_id, hBuf, 0, 0, 1.0, 0);
  hBuf = out.h_new.data;
  let npx = argmax(out.syl.data);
  let npt = argmax(out.tone.data);
  let cl = out.logits.data;
  let total = 0;

  const accumulate = (nxt) => {
    let maxL = -Infinity;
    for (let j = 0; j < cl.length; j++) if (cl[j] > maxL) maxL = cl[j];
    let z = 0;
    for (let j = 0; j < cl.length; j++) z += Math.exp(cl[j] - maxL);
    total += cl[nxt] - maxL - Math.log(z);
  };

  for (let i = 0; i < ids.length; i++) {
    if (i >= sLen) accumulate(ids[i]);  // 仅名用字计入惊讶度
    if (i === ids.length - 1) break;
    out = await state.step(gid, ids[i], hBuf, npx, npt, 1.0, Math.min(i + 1, posMax), hBuf);
    hBuf = out.h_new.data;
    npx = argmax(out.syl.data);
    npt = argmax(out.tone.data);
    cl = out.logits.data;
  }
  accumulate(state.core.meta.eos_id);
  return { total, avgNll: -total / (ids.length - sLen + 1) };
}

function scoreBand(score) {
  if (score >= 80) return ["大众流行", "用字组合高度贴合语料主流"];
  if (score >= 60) return ["偏流行", "比较常见的风格"];
  if (score >= 40) return ["均衡区间", "常见与独特之间"];
  if (score >= 20) return ["偏独特", "相对少见的组合方式"];
  return ["独特少见", "语料中罕见的风格"];
}

function animateScore(target) {
  const start = performance.now();
  const dur = 600;
  function tick(now) {
    const t = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - t, 3);
    els.scoreNum.textContent = Math.round(target * eased);
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

async function rateName() {
  if (!state.core || state.running) return;
  const { surname, given, error } = splitName(els.rateInput.value);
  els.status.className = "status";
  if (error) {
    els.rateResult.hidden = true;
    els.status.textContent = error;
    return;
  }

  state.running = true;
  els.rateBtn.disabled = true;
  try {
    const kind = state.core.meta.kind;
    const isPinyin = kind === "pinyin";
    const isV21 = kind === "pinyin-v2_1";
    const full = surname + given;
    let m, f;
    if (isV21) {
      [m, f] = await Promise.all([
        totalLogProbPinyinV21(full, surname, 0),
        totalLogProbPinyinV21(full, surname, 1),
      ]);
    } else if (isPinyin) {
      [m, f] = await Promise.all([
        totalLogProbPinyin(full, surname, 0),
        totalLogProbPinyin(full, surname, 1),
      ]);
    } else {
      [m, f] = await Promise.all([totalLogProb(given, 0), totalLogProb(given, 1)]);
    }
    // P(g|name) ∝ P(name|g)，均匀先验；softmax 前减最大值防溢出
    const mx = Math.max(m.total, f.total);
    const pM = Math.exp(m.total - mx) / (Math.exp(m.total - mx) + Math.exp(f.total - mx));
    // 分数按检测出的性别取对应模型的似然（校准参数 A/B 即按性别匹配似然拟合），
    // 而非始终用男模型，避免女名被系统性压低。
    const matched = pM >= 0.5 ? m : f;
    const score = Math.max(0, Math.round(state.core.calibration.A - state.core.calibration.B * matched.avgNll));

    els.rateResult.hidden = false;
    els.status.textContent = "";
    animateScore(score);
    const [band, desc] = scoreBand(score);
    els.scoreBand.replaceChildren(band, Object.assign(document.createElement("small"), { textContent: desc }));
    requestAnimationFrame(() => {
      els.barM.style.width = (pM * 100).toFixed(1) + "%";
      els.barF.style.width = ((1 - pM) * 100).toFixed(1) + "%";
      els.pctM.value = (pM * 100).toFixed(0) + "%";
      els.pctF.value = ((1 - pM) * 100).toFixed(0) + "%";
    });
  } catch (err) {
    console.error(err);
    els.status.textContent = `评估失败：${err.message}`;
  } finally {
    state.running = false;
    els.rateBtn.disabled = false;
  }
}

/* ---------- 事件绑定 ---------- */

if (els.modelVer) {
  els.modelVer.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    els.modelVer.querySelectorAll("button").forEach((b) => b.classList.remove("on"));
    btn.classList.add("on");
    const dir = MODEL_DIRS[btn.dataset.v] ?? "assets";
    if (dir !== state.assets) {
      state.assets = dir;
      try {
        localStorage.setItem(PREFS_KEY, JSON.stringify({ modelVer: btn.dataset.v }));
      } catch {
        /* 忽略 */
      }
      els.rateResult.hidden = true;
 const cacheRefresh = document.getElementById("cacheRefresh");
 if (cacheRefresh) {
   cacheRefresh.addEventListener("click", async (ev) => {
     ev.preventDefault();
     await clearModelCache();
   });
 }

 loadAll();
    }
  });
}

els.rateBtn.addEventListener("click", rateName);
els.rateInput.addEventListener("keydown", (ev) => ev.key === "Enter" && rateName());

loadAll();
