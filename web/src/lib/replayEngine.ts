import type { ActMap, Replay, Role } from "./types";

/**
 * ReplayEngine — the single playback clock for a replay.
 *
 * requestAnimationFrame-driven. The whole conversation is flattened into one
 * token array with a precomputed, deterministic schedule (cumulative ms at 1x
 * speed). Playback position is "elapsed virtual ms"; seeking (scrubbing the
 * heat timeline) just sets elapsed to the scheduled time of a token, so play,
 * pause, scrub and skip-to-end are all the same code path.
 *
 * Subscribers receive a tick only when the visible token index or the status
 * changes — never once per animation frame — and are expected to do their own
 * imperative updates (canvas draws, ref mutations) rather than setState per
 * token. tokenIndex === -1 means "before the first token".
 */

export type PlaybackStatus = "idle" | "playing" | "paused" | "ended";

export interface EngineTick {
  tokenIndex: number;
  turnIndex: number;
  status: PlaybackStatus;
}

export interface FlatToken {
  t: string;
  acts?: ActMap;
  turnIndex: number;
  role: Role;
  /** Index of this token within its turn. */
  indexInTurn: number;
}

export type TickListener = (tick: EngineTick) => void;

/** What the transport controls see of a tick. */
export type TransportTick = Pick<EngineTick, "tokenIndex" | "status">;

/** What PlaybackControls drives: a single ReplayEngine or a PairedTransport. */
export interface Transport {
  readonly length: number;
  getStatus(): PlaybackStatus;
  getSpeed(): number;
  setSpeed(mult: number): void;
  subscribe(fn: (tick: TransportTick) => void): () => void;
  toggle(): void;
  restart(): void;
  skipToEnd(): void;
}

/** Deterministic per-token jitter in [0,1) — stable across seeks/restarts. */
function jitter(i: number): number {
  let x = (i + 1) * 2654435761;
  x = Math.imul(x ^ (x >>> 16), 2246822519);
  x = Math.imul(x ^ (x >>> 13), 3266489917);
  return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
}

/** Base cadence: assistant turns stream ~45 tok/s with jitter; user turns
 * sweep in fast (they "arrive" as a block); a beat of silence between turns. */
const ASSISTANT_MS_PER_TOKEN = 1000 / 45;
const USER_MS_PER_TOKEN = 1000 / 260;
const TURN_GAP_MS = 620;

export class ReplayEngine implements Transport {
  readonly replay: Replay;
  readonly tokens: FlatToken[];
  /** tokens.length */
  readonly length: number;
  /** Flat token index at which each turn starts. */
  readonly turnStarts: number[];
  /** schedule[i] = virtual ms (at 1x) at which token i becomes visible. */
  readonly schedule: Float64Array;
  /** Total virtual duration at 1x. */
  readonly duration: number;

  private elapsed = 0; // virtual ms at 1x
  private speed = 1;
  private status: PlaybackStatus = "idle";
  private tokenIndex = -1;
  private raf: number | null = null;
  private lastFrame = 0;
  private listeners = new Set<TickListener>();

  constructor(replay: Replay) {
    this.replay = replay;
    this.tokens = [];
    this.turnStarts = [];
    replay.turns.forEach((turn, turnIndex) => {
      this.turnStarts.push(this.tokens.length);
      turn.tokens.forEach((tok, indexInTurn) => {
        this.tokens.push({ t: tok.t, acts: tok.acts, turnIndex, role: turn.role, indexInTurn });
      });
    });
    this.length = this.tokens.length;

    this.schedule = new Float64Array(this.length);
    let t = 0;
    for (let i = 0; i < this.length; i++) {
      const tok = this.tokens[i];
      if (tok.indexInTurn === 0) t += tok.turnIndex === 0 ? 350 : TURN_GAP_MS;
      if (tok.role === "user") {
        t += USER_MS_PER_TOKEN;
      } else {
        // 0.55x – 1.75x jitter around base cadence, plus an occasional
        // "thinking" hitch so the stream feels like real decoding.
        const j = 0.55 + jitter(i) * 1.2;
        const hitch = jitter(i * 7 + 3) > 0.965 ? 120 + jitter(i * 13 + 5) * 180 : 0;
        t += ASSISTANT_MS_PER_TOKEN * j + hitch;
      }
      this.schedule[i] = t;
    }
    this.duration = t + 400;
  }

  /* ------------------------------------------------ subscriptions */

  subscribe(fn: TickListener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  get current(): EngineTick {
    return {
      tokenIndex: this.tokenIndex,
      turnIndex: this.tokenIndex >= 0 ? this.tokens[this.tokenIndex].turnIndex : 0,
      status: this.status,
    };
  }

  private emit() {
    const tick = this.current;
    this.listeners.forEach((fn) => fn(tick));
  }

  /* ------------------------------------------------ transport */

  play() {
    if (this.status === "playing") return;
    if (this.status === "ended") {
      this.elapsed = 0;
      this.tokenIndex = -1;
    }
    this.status = "playing";
    this.lastFrame = performance.now();
    this.raf = requestAnimationFrame(this.frame);
    this.emit();
  }

  pause() {
    if (this.status !== "playing") return;
    this.stopRaf();
    this.status = "paused";
    this.emit();
  }

  toggle() {
    if (this.status === "playing") this.pause();
    else this.play();
  }

  restart() {
    this.stopRaf();
    this.elapsed = 0;
    this.tokenIndex = -1;
    this.status = "idle";
    this.emit();
    this.play();
  }

  skipToEnd() {
    this.stopRaf();
    this.elapsed = this.duration;
    this.tokenIndex = this.length - 1;
    this.status = "ended";
    this.emit();
  }

  /** Seek to a flat token index (scrubbing). Pauses playback. */
  seek(index: number) {
    const i = Math.max(0, Math.min(this.length - 1, Math.round(index)));
    this.stopRaf();
    this.elapsed = this.schedule[i];
    this.tokenIndex = i;
    this.status = "paused";
    this.emit();
  }

  setSpeed(mult: number) {
    this.speed = mult;
  }

  getSpeed(): number {
    return this.speed;
  }

  getStatus(): PlaybackStatus {
    return this.status;
  }

  /** Tear down: cancel rAF and drop listeners. */
  dispose() {
    this.stopRaf();
    this.listeners.clear();
    this.status = "paused";
  }

  /* ------------------------------------------------ internals */

  private stopRaf() {
    if (this.raf !== null) {
      cancelAnimationFrame(this.raf);
      this.raf = null;
    }
  }

  private frame = (now: number) => {
    if (this.status !== "playing") return;
    const dt = Math.min(now - this.lastFrame, 250); // clamp tab-switch jumps
    this.lastFrame = now;
    this.elapsed += dt * this.speed;

    // advance the token pointer (monotone during playback)
    let i = this.tokenIndex;
    while (i + 1 < this.length && this.schedule[i + 1] <= this.elapsed) i++;

    if (i !== this.tokenIndex) {
      this.tokenIndex = i;
      this.emit();
    }

    if (this.elapsed >= this.duration && this.tokenIndex >= this.length - 1) {
      this.stopRaf();
      this.status = "ended";
      this.emit();
      return;
    }
    this.raf = requestAnimationFrame(this.frame);
  };
}

/**
 * One transport for two runs of different length (the Steering Lab's split
 * screen). The pair counts as playing until the longer run finishes.
 */
export class PairedTransport implements Transport {
  readonly length: number;

  constructor(
    private readonly a: ReplayEngine,
    private readonly b: ReplayEngine,
  ) {
    this.length = Math.max(a.length, b.length);
  }

  getStatus(): PlaybackStatus {
    const s = [this.a.getStatus(), this.b.getStatus()];
    if (s.includes("playing")) return "playing";
    if (s.every((x) => x === "ended")) return "ended";
    return s.every((x) => x === "idle") ? "idle" : "paused";
  }

  getSpeed(): number {
    return this.a.getSpeed();
  }

  setSpeed(mult: number) {
    this.both((e) => e.setSpeed(mult));
  }

  subscribe(fn: (tick: TransportTick) => void): () => void {
    const forward = () =>
      fn({
        tokenIndex: Math.max(this.a.current.tokenIndex, this.b.current.tokenIndex),
        status: this.getStatus(),
      });
    const offs = [this.a.subscribe(forward), this.b.subscribe(forward)];
    return () => offs.forEach((off) => off());
  }

  /** Resume the runs that have not ended; if both have, start both over. */
  play() {
    const restart = this.getStatus() === "ended";
    this.both((e) => {
      if (restart || e.getStatus() !== "ended") e.play();
    });
  }

  pause() {
    this.both((e) => e.pause());
  }

  toggle() {
    if (this.getStatus() === "playing") this.pause();
    else this.play();
  }

  restart() {
    this.both((e) => e.restart());
  }

  skipToEnd() {
    this.both((e) => e.skipToEnd());
  }

  private both(fn: (e: ReplayEngine) => void) {
    fn(this.a);
    fn(this.b);
  }
}

/* ------------------------------------------------------------------ */
/* Derived series helpers (precomputed once per replay, shared by the  */
/* sparklines, gauges and heat strip so nothing recomputes per frame). */
/* ------------------------------------------------------------------ */

export interface FeatureSeries {
  /** featureId -> activation per flat token (dense, zeros filled in). */
  byFeature: Map<string, Float32Array>;
}

export function buildFeatureSeries(tokens: FlatToken[], featureIds: string[]): FeatureSeries {
  const byFeature = new Map<string, Float32Array>();
  for (const id of featureIds) byFeature.set(id, new Float32Array(tokens.length));
  tokens.forEach((tok, i) => {
    if (!tok.acts) return;
    for (const [id, v] of Object.entries(tok.acts)) {
      const arr = byFeature.get(id);
      if (arr) arr[i] = v;
    }
  });
  return { byFeature };
}
