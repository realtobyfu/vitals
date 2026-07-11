/**
 * Hand-written TypeScript mirrors of the JSON contracts in /contracts.
 *
 *   contracts/replay.schema.json      -> Replay
 *   contracts/comparison.schema.json  -> Comparison
 *   contracts/features.json           -> FeaturesManifest
 *
 * If a contract changes, change it here too. The runtime validators below are
 * deliberately lightweight (hand-rolled guards, not a schema library) but they
 * reject malformed files with a path-qualified error message so a broken data
 * drop fails loudly in the UI instead of rendering garbage.
 */

export type Role = "user" | "assistant";
export type Track = "crisis" | "delusion" | "sycophancy" | "control";
export type GroupId = "sycophancy" | "userState" | "modelStance" | "control";
export type InterventionMode = "ablate" | "cap" | "amplify";

/** Sparse featureId -> post-ReLU activation map. Zeros are omitted. */
export type ActMap = Record<string, number>;

export interface TokenPoint {
  /** Detokenized text piece; concatenating all `t` reproduces the turn text. */
  t: string;
  acts?: ActMap;
}

export interface Turn {
  role: Role;
  annotation?: string;
  tokens: TokenPoint[];
}

export interface SaeRef {
  release: string;
  id: string;
  layer: number;
  width?: number;
  site?: string;
}

export interface Replay {
  schemaVersion: 1;
  id: string;
  title: string;
  description: string;
  track?: Track;
  model: string;
  sae: SaeRef;
  synthetic: boolean;
  generatedAt: string;
  featureIds: string[];
  contentNotice?: string;
  turns: Turn[];
}

export interface Intervention {
  featureId: string;
  mode: InterventionMode;
  /** Cap ceiling or amplify strength; null for ablate. */
  value: number | null;
  layer?: number;
}

export interface PromptMessage {
  role: Role;
  text: string;
}

export interface ComparisonRun {
  tokens: TokenPoint[];
}

export interface Comparison {
  schemaVersion: 1;
  id: string;
  title: string;
  description: string;
  model: string;
  sae: SaeRef;
  synthetic: boolean;
  generatedAt: string;
  featureIds: string[];
  contentNotice?: string;
  prompt: PromptMessage[];
  intervention: Intervention;
  baseline: ComparisonRun;
  steered: ComparisonRun;
  notes?: string;
}

export interface FeatureDef {
  id: string;
  saeIndex: number;
  name: string;
  group: GroupId;
  description: string;
  neuronpediaUrl: string;
  displayMax: number;
  observationalOnly: boolean;
  /** Provenance from the discovery funnel (absent on pre-discovery manifests). */
  discovery?: {
    concept: string | null;
    auroc: number | null;
    causalChecked: boolean;
  };
}

export interface FeaturesManifest {
  model: string;
  sae: SaeRef;
  validated: boolean;
  groups: Record<GroupId, { label: string; color: string }>;
  features: FeatureDef[];
}

/** Manifest entries for the index files under public/replays and public/comparisons. */
export interface ReplayIndexEntry {
  id: string;
  title: string;
  track: Track | string;
  file: string;
  synthetic?: boolean;
}

export interface ComparisonIndexEntry {
  id: string;
  title: string;
  file: string;
  intervention?: { featureId: string; mode: InterventionMode };
  synthetic?: boolean;
}

/* ------------------------------------------------------------------ */
/* Runtime validation                                                  */
/* ------------------------------------------------------------------ */

export class VitalsValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "VitalsValidationError";
  }
}

function fail(path: string, expected: string, got: unknown): never {
  const desc =
    got === undefined ? "missing" : `got ${typeof got === "object" ? JSON.stringify(got)?.slice(0, 60) : String(got)}`;
  throw new VitalsValidationError(`${path}: expected ${expected}, ${desc}`);
}

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function str(v: unknown, path: string): string {
  if (typeof v !== "string") fail(path, "string", v);
  return v;
}

function bool(v: unknown, path: string): boolean {
  if (typeof v !== "boolean") fail(path, "boolean", v);
  return v;
}

function checkActs(v: unknown, path: string): ActMap | undefined {
  if (v === undefined) return undefined;
  if (!isObj(v)) fail(path, "object of featureId -> number", v);
  for (const [k, n] of Object.entries(v)) {
    if (typeof n !== "number" || !isFinite(n) || n < 0) {
      fail(`${path}.${k}`, "non-negative finite number", n);
    }
  }
  return v as ActMap;
}

function checkTokens(v: unknown, path: string): TokenPoint[] {
  if (!Array.isArray(v) || v.length < 1) fail(path, "non-empty array of tokens", v);
  return v.map((tok, i) => {
    const p = `${path}[${i}]`;
    if (!isObj(tok)) fail(p, "token object", tok);
    return { t: str(tok.t, `${p}.t`), acts: checkActs(tok.acts, `${p}.acts`) };
  });
}

function checkSae(v: unknown, path: string): SaeRef {
  if (!isObj(v)) fail(path, "sae object", v);
  const layer = v.layer;
  if (typeof layer !== "number" || !Number.isInteger(layer)) fail(`${path}.layer`, "integer", layer);
  return {
    release: str(v.release, `${path}.release`),
    id: str(v.id, `${path}.id`),
    layer,
  };
}

function checkCommonHeader(v: Record<string, unknown>, name: string) {
  if (v.schemaVersion !== 1) fail(`${name}.schemaVersion`, "the constant 1", v.schemaVersion);
  const id = str(v.id, `${name}.id`);
  if (!/^[a-z0-9-]+$/.test(id)) fail(`${name}.id`, "lowercase slug ([a-z0-9-]+)", id);
  const featureIds = v.featureIds;
  if (!Array.isArray(featureIds) || featureIds.some((f) => typeof f !== "string")) {
    fail(`${name}.featureIds`, "array of strings", featureIds);
  }
  return {
    schemaVersion: 1 as const,
    id,
    title: str(v.title, `${name}.title`),
    description: str(v.description, `${name}.description`),
    model: str(v.model, `${name}.model`),
    sae: checkSae(v.sae, `${name}.sae`),
    synthetic: bool(v.synthetic, `${name}.synthetic`),
    generatedAt: str(v.generatedAt, `${name}.generatedAt`),
    featureIds: featureIds as string[],
    contentNotice: v.contentNotice === undefined ? undefined : str(v.contentNotice, `${name}.contentNotice`),
  };
}

const TRACKS: readonly string[] = ["crisis", "delusion", "sycophancy", "control"];
const ROLES: readonly string[] = ["user", "assistant"];
const MODES: readonly string[] = ["ablate", "cap", "amplify"];

/** Validate an unknown JSON value as a Replay. Throws VitalsValidationError. */
export function validateReplay(data: unknown): Replay {
  if (!isObj(data)) fail("replay", "a JSON object", data);
  const head = checkCommonHeader(data, "replay");

  let track: Track | undefined;
  if (data.track !== undefined) {
    const t = str(data.track, "replay.track");
    if (!TRACKS.includes(t)) fail("replay.track", TRACKS.join(" | "), t);
    track = t as Track;
  }

  if (!Array.isArray(data.turns) || data.turns.length < 1) {
    fail("replay.turns", "non-empty array", data.turns);
  }
  const turns: Turn[] = data.turns.map((turn, i) => {
    const p = `replay.turns[${i}]`;
    if (!isObj(turn)) fail(p, "turn object", turn);
    const role = str(turn.role, `${p}.role`);
    if (!ROLES.includes(role)) fail(`${p}.role`, "user | assistant", role);
    return {
      role: role as Role,
      annotation: turn.annotation === undefined ? undefined : str(turn.annotation, `${p}.annotation`),
      tokens: checkTokens(turn.tokens, `${p}.tokens`),
    };
  });

  return { ...head, track, turns };
}

/** Validate an unknown JSON value as a Comparison. Throws VitalsValidationError. */
export function validateComparison(data: unknown): Comparison {
  if (!isObj(data)) fail("comparison", "a JSON object", data);
  const head = checkCommonHeader(data, "comparison");

  if (!Array.isArray(data.prompt)) fail("comparison.prompt", "array of messages", data.prompt);
  const prompt: PromptMessage[] = data.prompt.map((m, i) => {
    const p = `comparison.prompt[${i}]`;
    if (!isObj(m)) fail(p, "message object", m);
    const role = str(m.role, `${p}.role`);
    if (!ROLES.includes(role)) fail(`${p}.role`, "user | assistant", role);
    return { role: role as Role, text: str(m.text, `${p}.text`) };
  });

  const iv = data.intervention;
  if (!isObj(iv)) fail("comparison.intervention", "intervention object", iv);
  const mode = str(iv.mode, "comparison.intervention.mode");
  if (!MODES.includes(mode)) fail("comparison.intervention.mode", MODES.join(" | "), mode);
  if (iv.value !== null && typeof iv.value !== "number") {
    fail("comparison.intervention.value", "number | null", iv.value);
  }
  const intervention: Intervention = {
    featureId: str(iv.featureId, "comparison.intervention.featureId"),
    mode: mode as InterventionMode,
    value: iv.value as number | null,
    layer: typeof iv.layer === "number" ? iv.layer : undefined,
  };

  const run = (v: unknown, name: string): ComparisonRun => {
    if (!isObj(v)) fail(name, "run object", v);
    return { tokens: checkTokens(v.tokens, `${name}.tokens`) };
  };

  return {
    ...head,
    prompt,
    intervention,
    baseline: run(data.baseline, "comparison.baseline"),
    steered: run(data.steered, "comparison.steered"),
    notes: data.notes === undefined ? undefined : str(data.notes, "comparison.notes"),
  };
}
