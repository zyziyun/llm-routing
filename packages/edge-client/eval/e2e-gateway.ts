// End-to-end check against a RUNNING gateway: the on-device router with the
// real CloudEngine, so an escalated turn travels the whole path
//   classify -> local model -> gate -> redact -> POST /v1/chat/completions.
// The local model is the mock engine, so this runs under plain Node.
//
//   GATEWAY_URL=http://localhost:8000 node eval/e2e-gateway.ts

import { EdgeRouter } from "../src/core/router.ts";
import { CloudEngine } from "../src/engines/cloud.ts";
import { MockLocalEngine } from "../src/engines/mock.ts";

const baseUrl = process.env.GATEWAY_URL ?? "http://localhost:8000";
const token = process.env.GATEWAY_TOKEN ?? "dev-key";
const router = new EdgeRouter(new MockLocalEngine(), new CloudEngine({ baseUrl, token }));

const prompts = [
  "What is the capital of France?",
  "Design a distributed rate limiter, reason about the consistency trade-offs, and email the plan to ana@example.com.",
];

let failed = false;
for (const prompt of prompts) {
  const r = await router.route({ prompt });
  const pii = r.redactedEntities.map((e) => `${e.type}x${e.count}`).join(",") || "none";
  console.log(
    `  difficulty=${r.difficulty.padEnd(6)} keptLocal=${String(r.keptLocal).padEnd(5)} ` +
      `bytesToCloud=${String(r.bytesToCloud).padEnd(4)} redacted=${pii.padEnd(8)} model=${r.final.model}`,
  );
  if (r.keptLocal && r.bytesToCloud !== 0) failed = true;
  if (!r.keptLocal && r.final.text.length === 0) failed = true;
}
if (failed) {
  console.error("e2e check failed");
  process.exit(1);
}
