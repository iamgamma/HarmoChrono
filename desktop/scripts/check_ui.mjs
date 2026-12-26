#!/usr/bin/env node
/**
 * Validates desktop/ui/ integrity:
 *   1. Valid JSON in en and vi _locales/messages.json
 *   2. Every data-text, data-title, data-label in index.html exists in BOTH en & vi
 *   3. Every static tr("key") call in studio.js exists in BOTH en & vi
 *   4. Every $("id") queried in studio.js exists in index.html
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const html = fs.readFileSync(path.join(root, "ui/index.html"), "utf8");
const js = fs.readFileSync(path.join(root, "ui/studio.js"), "utf8");
const en = JSON.parse(fs.readFileSync(path.join(root, "ui/_locales/en/messages.json"), "utf8"));
const vi = JSON.parse(fs.readFileSync(path.join(root, "ui/_locales/vi/messages.json"), "utf8"));

let failures = 0;
function fail(msg) {
  console.error("FAIL:", msg);
  failures++;
}

// 1. HTML data-text / data-title / data-label keys
for (const m of html.matchAll(/data-(?:text|title|label)="([^"]+)"/g)) {
  const key = m[1];
  if (!en[key]?.message) fail(`Missing EN key for HTML attribute: ${key}`);
  if (!vi[key]?.message) fail(`Missing VI key for HTML attribute: ${key}`);
}

// 2. Static tr("key") calls in studio.js (exclude dynamic prefix concatenations like tr("badge_" + x))
for (const m of js.matchAll(/\btr\(\s*"([A-Za-z0-9_]+)"\s*[,)]/g)) {
  const key = m[1];
  if (!en[key]?.message) fail(`Missing EN key for tr("${key}")`);
  if (!vi[key]?.message) fail(`Missing VI key for tr("${key}")`);
}
for (const badge of ["GOOD", "TOO_SHORT", "TOO_QUIET", "CLIPPING", "HIGH_NOISE_OR_OVERLAP", "TWO_VOICES"]) {
  const key = `badge_${badge}`;
  if (!en[key]?.message) fail(`Missing EN key for ${key}`);
  if (!vi[key]?.message) fail(`Missing VI key for ${key}`);
}

// 3. DOM IDs queried via $("id") in studio.js
const htmlIds = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
for (const m of js.matchAll(/\$\(\s*"([^"]+)"\s*\)/g)) {
  const id = m[1];
  if (!htmlIds.has(id)) fail(`studio.js references missing DOM id: #${id}`);
}

if (failures > 0) {
  process.exit(1);
}
console.log(
  `OK: Validated ${Object.keys(en).length} EN / ${Object.keys(vi).length} VI locale keys and ${htmlIds.size} DOM IDs.`
);
