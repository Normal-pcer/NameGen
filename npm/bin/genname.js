#!/usr/bin/env node
"use strict";

const { spawnSync } = require("node:child_process");
const path = require("node:path");
const { detectPython } = require("../index.js");

const pythonDir = path.join(__dirname, "..", "python");
const args = process.argv.slice(2);
const r = spawnSync(detectPython(), ["-m", "genname.cli", ...args], {
  cwd: pythonDir,
  stdio: "inherit",
  windowsHide: true,
});
process.exit(r.status ?? 1);