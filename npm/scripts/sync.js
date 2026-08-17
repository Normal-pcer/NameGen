"use strict";

const fs = require("node:fs");
const path = require("node:path");

const root = path.join(__dirname, "..", "..");
const dest = path.join(__dirname, "..", "python");

fs.rmSync(dest, { recursive: true, force: true });
fs.mkdirSync(path.join(dest, "genname"), { recursive: true });

for (const f of fs.readdirSync(path.join(root, "genname"))) {
  if (f === "__pycache__") continue;
  fs.copyFileSync(path.join(root, "genname", f), path.join(dest, "genname", f));
}
fs.copyFileSync(path.join(root, "name_model.pt"), path.join(dest, "name_model.pt"));
console.log("synced -> npm/python/");