import type { ActMap, Intervention, Role, TokenPoint } from "./types";

/**
 * SSE client for live mode, per contracts/sse-protocol.md.
 *
 * The frontend POSTs to /api/live (a reverse proxy in front of the server's
 * POST /api/generate) and reads a text/event-stream response. Every `data:`
 * payload is one JSON object with a `type` discriminator. Events for the same
 * token index arrive token-first, then vitals.
 *
 * Only used when NEXT_PUBLIC_VITALS_LIVE=1 — the public demo is replay-only
 * and this module is never exercised there.
 */

export interface LiveMessage {
  role: Role;
  content: string;
}

export interface LiveRequest {
  messages: LiveMessage[];
  intervention: Intervention | null;
  maxTokens?: number;
  temperature?: number;
}

export interface TokenEvent {
  type: "token";
  index: number;
  t: string;
}

export interface VitalsEvent {
  type: "vitals";
  index: number;
  acts: ActMap;
}

export interface PromptVitalsEvent {
  type: "prompt_vitals";
  tokens: TokenPoint[];
}

export interface DoneEvent {
  type: "done";
  tokenCount: number;
  latencyMs: number;
  intervention: Intervention | null;
}

export interface ErrorEvent {
  type: "error";
  message: string;
}

export type LiveEvent = TokenEvent | VitalsEvent | PromptVitalsEvent | DoneEvent | ErrorEvent;

export class LiveRateLimitError extends Error {
  constructor() {
    super("Live mode is rate-limited right now — the replay scenarios are always available.");
    this.name = "LiveRateLimitError";
  }
}

export const LIVE_ENDPOINT = "/api/live";

export function isLiveEnabled(): boolean {
  return process.env.NEXT_PUBLIC_VITALS_LIVE === "1";
}

function parseEvent(payload: string): LiveEvent | null {
  let obj: unknown;
  try {
    obj = JSON.parse(payload);
  } catch {
    return null;
  }
  if (typeof obj !== "object" || obj === null) return null;
  const type = (obj as { type?: unknown }).type;
  if (
    type === "token" ||
    type === "vitals" ||
    type === "prompt_vitals" ||
    type === "done" ||
    type === "error"
  ) {
    return obj as LiveEvent;
  }
  return null;
}

/**
 * Open a live generation stream and yield protocol events as they arrive.
 *
 *   for await (const ev of streamLive(req, { signal })) { ... }
 *
 * Throws LiveRateLimitError on HTTP 429 (callers fall back to a notice
 * pointing at replay mode) and Error on other transport failures.
 */
export async function* streamLive(
  request: LiveRequest,
  opts: { signal?: AbortSignal; endpoint?: string } = {},
): AsyncGenerator<LiveEvent, void, void> {
  const res = await fetch(opts.endpoint ?? LIVE_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({
      messages: request.messages,
      intervention: request.intervention,
      maxTokens: request.maxTokens ?? 512,
      temperature: request.temperature ?? 0.7,
    }),
    signal: opts.signal,
  });

  if (res.status === 429) throw new LiveRateLimitError();
  if (!res.ok || !res.body) {
    throw new Error(`Live endpoint failed: HTTP ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // SSE frames are separated by a blank line; each frame may carry
      // multiple `data:` lines that concatenate into one payload.
      let sep: number;
      while ((sep = buffer.search(/\r?\n\r?\n/)) !== -1) {
        const frame = buffer.slice(0, sep);
        buffer = buffer.slice(sep).replace(/^\r?\n\r?\n/, "");
        const payload = frame
          .split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart())
          .join("\n");
        if (!payload) continue;
        const ev = parseEvent(payload);
        if (ev) yield ev;
        if (ev && (ev.type === "done" || ev.type === "error")) return;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export interface LiveHandlers {
  onToken?: (ev: TokenEvent) => void;
  onVitals?: (ev: VitalsEvent) => void;
  onPromptVitals?: (ev: PromptVitalsEvent) => void;
  onDone?: (ev: DoneEvent) => void;
  onError?: (message: string) => void;
}

/** Callback-flavored wrapper around streamLive. Returns an abort function. */
export function runLive(request: LiveRequest, handlers: LiveHandlers): () => void {
  const controller = new AbortController();
  (async () => {
    try {
      for await (const ev of streamLive(request, { signal: controller.signal })) {
        switch (ev.type) {
          case "token":
            handlers.onToken?.(ev);
            break;
          case "vitals":
            handlers.onVitals?.(ev);
            break;
          case "prompt_vitals":
            handlers.onPromptVitals?.(ev);
            break;
          case "done":
            handlers.onDone?.(ev);
            break;
          case "error":
            handlers.onError?.(ev.message);
            break;
        }
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      handlers.onError?.(err instanceof Error ? err.message : String(err));
    }
  })();
  return () => controller.abort();
}
