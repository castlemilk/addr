// Private, line-delimited input from the Go property service. Keep stdout
// reserved for replies and never echo an internal error or a path to a client.
import { createInterface } from "node:readline";
import { EvidenceError, readEvidence } from "../src/lib/explorer/evidence";

async function run() {
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of lines) {
    try {
      const data = await readEvidence(JSON.parse(line), AbortSignal.timeout(55_000));
      process.stdout.write(JSON.stringify({ data }) + "\n");
    } catch (error) {
      const reply = error instanceof EvidenceError
        ? { status: error.status, error: error.message }
        : { status: 503 };
      if (!(error instanceof EvidenceError)) console.error("Property evidence unavailable", error);
      process.stdout.write(JSON.stringify(reply) + "\n");
    }
  }
}

void run();
