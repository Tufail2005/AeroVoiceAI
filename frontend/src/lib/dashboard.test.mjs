import test from "node:test";
import assert from "node:assert/strict";
import {
  formatDurationMs,
  formatLatencyMs,
  formatPercent,
  formatDateTime,
  statusBadgeClasses,
} from "../../.dashboard-test-dist/format.js";

test("formatDurationMs handles null, ms, seconds, and minutes", () => {
  assert.equal(formatDurationMs(null), "—");
  assert.equal(formatDurationMs(undefined), "—");
  assert.equal(formatDurationMs(Number.NaN), "—");
  assert.equal(formatDurationMs(450), "450 ms");
  assert.equal(formatDurationMs(3167.5), "3.2 s");
  assert.equal(formatDurationMs(125000), "2m 5s");
});

test("formatLatencyMs handles missing values honestly as N/A", () => {
  assert.equal(formatLatencyMs(null), "N/A");
  assert.equal(formatLatencyMs(undefined), "N/A");
  assert.equal(formatLatencyMs(46.93), "47 ms");
  assert.equal(formatLatencyMs(2473.36), "2.47 s");
});

test("formatPercent formats ratios cleanly and avoids misleading zeros", () => {
  assert.equal(formatPercent(null), "—");
  assert.equal(formatPercent(0), "0.0%");
  assert.equal(formatPercent(0.75), "75.0%");
  assert.equal(formatPercent(1), "100.0%");
});

test("formatDateTime handles invalid or missing timestamps", () => {
  assert.equal(formatDateTime(null), "—");
  assert.equal(formatDateTime("not-a-date"), "—");
  const out = formatDateTime("2026-12-27T09:00:00Z");
  assert.ok(typeof out === "string" && out.length > 0 && out !== "—");
});

test("statusBadgeClasses distinguishes success, warning, error, and info states", () => {
  assert.match(statusBadgeClasses("completed"), /emerald/);
  assert.match(statusBadgeClasses("booking_committed"), /emerald/);
  assert.match(statusBadgeClasses("degraded"), /amber/);
  assert.match(statusBadgeClasses("interrupted"), /amber/);
  assert.match(statusBadgeClasses("failed"), /red/);
  assert.match(statusBadgeClasses("server_interrupted"), /red/);
  assert.match(statusBadgeClasses("recovered"), /blue/);
  assert.match(statusBadgeClasses("idempotent_replay"), /blue/);
  assert.match(statusBadgeClasses("unknown_custom"), /gray/);
});
