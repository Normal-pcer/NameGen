"use strict";

const { spawn, spawnSync } = require("node:child_process");
const path = require("node:path");
const readline = require("node:readline");

const PYTHON_DIR = path.join(__dirname, "python");

let cachedPython = null;

function detectPython() {
  if (cachedPython) return cachedPython;
  const env = process.env.GENNAME_PYTHON;
  const candidates = env ? [env] : process.platform === "win32" ? ["python", "py"] : ["python3", "python"];
  for (const bin of candidates) {
    try {
      const r = spawnSync(bin, ["--version"], { stdio: "ignore" });
      if (r.status === 0) {
        cachedPython = bin;
        return bin;
      }
    } catch {
      /* try next */
    }
  }
  throw new Error(
    "未找到 Python（需要 Python 3.10+ 且已安装 torch）。可通过 GENNAME_PYTHON 环境变量指定。"
  );
}

class GenName {
  constructor(options = {}) {
    this.pythonBin = options.pythonBin || detectPython();
    this.pythonDir = options.pythonDir || PYTHON_DIR;
    this.model = options.model || path.join(this.pythonDir, "name_model.pt");
    this.spawnTimeout = options.spawnTimeout ?? 30000;
    this._proc = null;
    this._rl = null;
    this._pending = new Map();
    this._nextId = 1;
    this._ready = null;
  }

  _ensure() {
    if (this._proc) return Promise.resolve();
    if (this._ready) return this._ready;
    this._ready = new Promise((resolve, reject) => {
      const proc = spawn(this.pythonBin, ["-m", "genname.rpc", "--model", this.model], {
        cwd: this.pythonDir,
        stdio: ["pipe", "pipe", "pipe"],
        windowsHide: true,
      });
      this._proc = proc;
      const timer = setTimeout(() => {
        reject(new Error("启动 Python 服务超时"));
        proc.kill();
      }, this.spawnTimeout);

      proc.stderr.on("data", (d) => {
        const s = d.toString().trim();
        if (s) console.error(`[genname] ${s}`);
      });
      proc.on("error", (e) => {
        clearTimeout(timer);
        reject(new Error(`启动 Python 失败: ${e.message}`));
      });
      proc.on("exit", (code) => {
        clearTimeout(timer);
        this._proc = null;
        this._rl = null;
        this._ready = null;
        for (const { reject: rj } of this._pending.values()) {
          rj(new Error(`Python 进程意外退出 (code=${code})`));
        }
        this._pending.clear();
      });

      this._rl = readline.createInterface({ input: proc.stdout });
      this._rl.on("line", (line) => {
        let msg;
        try {
          msg = JSON.parse(line);
        } catch {
          return;
        }
        const entry = this._pending.get(msg.id);
        if (!entry) return;
        this._pending.delete(msg.id);
        clearTimeout(entry.timer);
        if (msg.error) entry.reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else entry.resolve(msg.result);
      });

      const self = this;
      this._pending.set("__ready__", {
        resolve: () => {
          clearTimeout(timer);
          resolve();
        },
        reject,
        timer,
      });
      this._callRaw("ping", {}).then(
        () => {
          this._pending.delete("__ready__");
          resolve();
        },
        (e) => {
          this._pending.delete("__ready__");
          reject(e);
        }
      );
    });
    return this._ready;
  }

  _callRaw(method, params) {
    if (!this._proc) return Promise.reject(new Error("进程未启动"));
    const id = this._nextId++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject, timer: null });
      this._proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });
  }

  async _call(method, params) {
    await this._ensure();
    return this._callRaw(method, params);
  }

  async generate(options = {}) {
    const {
      gender = "男",
      count = 20,
      temp = 1.2,
      topk = 50,
      seed = null,
      dedup = true,
      givenLen = 2,
      topSurnames = 100,
    } = options;
    const r = await this._call("generate", {
      gender,
      count,
      temp,
      topk,
      seed,
      dedup,
      given_len: givenLen,
      top_surnames: topSurnames,
    });
    return r.names;
  }

  async info() {
    return this._call("info", {});
  }

  async ping() {
    return this._call("ping", {});
  }

  async close() {
    if (!this._proc) return;
    const proc = this._proc;
    try {
      proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "exit" }) + "\n");
    } catch {
      /* ignore */
    }
    await new Promise((resolve) => {
      proc.once("exit", resolve);
      setTimeout(resolve, 2000);
    });
    proc.kill();
    this._proc = null;
    this._rl = null;
    this._ready = null;
  }
}

module.exports = { GenName, detectPython };