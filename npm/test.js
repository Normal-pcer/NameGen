"use strict";

const assert = require("node:assert");
const { GenName } = require("./index.js");

async function main() {
  const tool = new GenName();
  const info = await tool.info();
  console.log("info:", JSON.stringify(info));

  const male = await tool.generate({ gender: "男", count: 5, seed: 1 });
  const female = await tool.generate({ gender: "女", count: 5, seed: 1 });
  console.log("男:", male.join(" "));
  console.log("女:", female.join(" "));

  assert.strictEqual(male.length, 5);
  assert.strictEqual(female.length, 5);
  assert.strictEqual(new Set(male).size, 5, "男名不应重复");
  assert.strictEqual(new Set(female).size, 5, "女名不应重复");

  await tool.close();
  console.log("OK");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});