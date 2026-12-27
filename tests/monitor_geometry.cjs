// Run with node --test tests/monitor_geometry.cjs. Use the actual SVG from the local monitor.
// https://nodejs.org/api/test.html and https://developer.mozilla.org/en-US/docs/Web/SVG/Tutorials/SVG_from_scratch/Paths
const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");

test("the four labelled limits coincide with the two jet axis endpoints", () => {
  const file = join(__dirname, "../src/collider_ml/dashboard/static/monitor.js");
  // The pending request leaves polling inactive while the pure drawing function runs.
  const context = { clearTimeout, document: { getElementById: () => ({}) }, fetch: () => new Promise(() => {}) };
  runInNewContext(readFileSync(file, "utf8"), context);
  for (const limit of [1, 2.4]) {
    const constituents = [[-limit, 0], [limit, 0], [0, limit], [0, -limit]]
      .map(([deta, dphi]) => ({ deta, dphi, pt: 1 }));
    const svg = context.jet({ constituents }, limit);
    const [left, y, right, x, top, bottom] = svg.match(/<path d="([^"]+)"/)[1]
      .match(/[\d.]+/g).map(Number);
    const observed = Array.from(svg.matchAll(/<circle cx="([^"]+)" cy="([^"]+)"/g),
      ([, cx, cy]) => [Number(cx), Number(cy)]);
    assert.deepEqual(observed, [[left, y], [right, y], [x, top], [x, bottom]]);
    assert.equal(right - left, bottom - top);
  }
});
