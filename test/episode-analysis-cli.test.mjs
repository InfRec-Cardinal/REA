import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("../eval/analyse_episodes.mjs", import.meta.url));

async function analyse(t, records) {
  const dir = await mkdtemp(join(tmpdir(), "rea-episode-analysis-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const file = join(dir, "episodes.jsonl");
  const original = Buffer.from(records.map(record => typeof record === "string" ? record : JSON.stringify(record)).join("\n") + "\n");
  await writeFile(file, original);
  const output = JSON.parse(execFileSync(process.execPath, [script, file, "--json"], { encoding: "utf8" }));
  return { output, original, after: await readFile(file) };
}

const step = i => ({ k: "step", s: "session-1", t: "trace-task", seq: i, at: i + 1, out: "neutral", ok: i !== 0 });

test("analysis counts long sessions without rewriting their trace", async t => {
  const { output, original, after } = await analyse(t, Array.from({ length: 513 }, (_, i) => step(i)));
  assert.equal(after.equals(original), true, "analysis must not alter input bytes");
  assert.equal(output["trace-task"].sessions[0].steps, 513);
  assert.equal(output["trace-task"].sessions[0].refusal_rate, 0.002);
});

test("analysis ignores malformed records without deleting them", async t => {
  const { output, original, after } = await analyse(t, [step(0), "not-a-json-line", step(1)]);
  assert.equal(after.equals(original), true, "analysis must not remove malformed lines");
  assert.equal(output["trace-task"].sessions[0].steps, 2);
});

test("analysis preserves a short valid trace and its digest", async t => {
  const { output, original, after } = await analyse(t, [step(0), step(1)]);
  assert.equal(after.equals(original), true);
  assert.equal(output["trace-task"].sessions[0].steps, 2);
});
