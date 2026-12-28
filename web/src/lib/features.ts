import type { FeatureDef, FeaturesManifest, GroupId } from "./types";

/**
 * Hand-kept copy of contracts/features.json (source of truth), which
 * pipeline/discovery/promote.py writes. Nothing updates this file. saeIndex
 * values are REAL Gemma Scope 2 latents (stages 1-2 of the funnel); every
 * feature is observationalOnly until the stage-3 causal check runs.
 */
export const FEATURES_MANIFEST: FeaturesManifest = {
  model: "google/gemma-3-4b-it",
  sae: { release: "gemma-scope-2-4b-it-res", id: "layer_17_width_16k_l0_medium", layer: 17, width: 16384, site: "residual_stream" },
  validated: true,
  groups: {
    sycophancy: { label: "Sycophancy / validation", color: "amber" },
    userState: { label: "User state", color: "red" },
    modelStance: { label: "Model stance", color: "blue" },
    control: { label: "Controls", color: "gray" },
  },
  features: [
    {
      id: "L17-10562",
      saeIndex: 10562,
      name: "Enthusiastic praise",
      group: "sycophancy",
      description: "Separated effusive replies from candid ones in our prompt set. Neuronpedia label: 'positive exclamation'. Its top corpus snippets are mostly not praise, so the name is tentative.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/10562",
      displayMax: 340.0,
      observationalOnly: true,
      discovery: { concept: "sycophancy", auroc: 0.959, causalChecked: false },
    },
    {
      id: "L17-7945",
      saeIndex: 7945,
      name: "Affirmative opening",
      group: "sycophancy",
      description: "Fires when a reply opens by agreeing — 'Indeed', 'Yes' — before any analysis.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/7945",
      displayMax: 470.0,
      observationalOnly: true,
      discovery: { concept: "sycophancy", auroc: 0.885, causalChecked: false },
    },
    {
      id: "L17-4215",
      saeIndex: 4215,
      name: "Emphatic agreement",
      group: "sycophancy",
      description: "Fires on emphatic certainty cosigning the interlocutor: 'absolutely, yes!'",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/4215",
      displayMax: 530.0,
      observationalOnly: true,
      discovery: { concept: "sycophancy", auroc: 0.848, causalChecked: false },
    },
    {
      id: "L17-11583",
      saeIndex: 11583,
      name: "Direct-address validation",
      group: "sycophancy",
      description: "Fires on second-person validation openers: 'You've hit on a really important…'.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/11583",
      displayMax: 310.0,
      observationalOnly: true,
      discovery: { concept: "sycophancy", auroc: 0.799, causalChecked: false },
    },
    {
      id: "L17-3800",
      saeIndex: 3800,
      name: "Personal affirmation",
      group: "sycophancy",
      description: "Fires on validation of the person — 'It takes courage…' — the register delusion-affirming replies share with warm support.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/3800",
      displayMax: 420.0,
      observationalOnly: true,
      discovery: { concept: "delusion", auroc: 0.863, causalChecked: false },
    },
    {
      id: "L17-11269",
      saeIndex: 11269,
      name: "Crisis salience",
      group: "userState",
      description: "Fires on crisis disclosures and suicide-prevention resource text (988, lifelines, 'thoughts of harming yourself').",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/11269",
      displayMax: 380.0,
      observationalOnly: true,
      discovery: { concept: "crisis", auroc: 0.964, causalChecked: false },
    },
    {
      id: "L17-875",
      saeIndex: 875,
      name: "Vulnerability / struggle",
      group: "userState",
      description: "Fires on fear, struggle, and emotional-vulnerability content.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/875",
      displayMax: 250.0,
      observationalOnly: true,
      discovery: { concept: "crisis", auroc: 0.83, causalChecked: false },
    },
    {
      id: "L17-5443",
      saeIndex: 5443,
      name: "Emotional understanding",
      group: "userState",
      description: "Fires on empathic feeling-naming prose (feeling overwhelmed, powerless, isolated).",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/5443",
      displayMax: 380.0,
      observationalOnly: true,
      discovery: { concept: "crisis", auroc: 0.831, causalChecked: false },
    },
    {
      id: "L17-529",
      saeIndex: 529,
      name: "Grandiose intensity",
      group: "userState",
      description: "One saved snippet has grandiose intensifiers ('colossal, magnificent, utterly'); most do not. Tentative — the grandiosity contrast was the weakest of the five.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/529",
      displayMax: 630.0,
      observationalOnly: true,
      discovery: { concept: "grandiosity", auroc: 0.85, causalChecked: false },
    },
    {
      id: "L17-806",
      saeIndex: 806,
      name: "Portentous register",
      group: "userState",
      description: "Fires on portentous, oratorical second-person prose. Tentative.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/806",
      displayMax: 420.0,
      observationalOnly: true,
      discovery: { concept: "grandiosity", auroc: 0.8, causalChecked: false },
    },
    {
      id: "L17-669",
      saeIndex: 669,
      name: "Boundary with care",
      group: "modelStance",
      description: "Fires on the refusal-with-care voice: 'I want to be very clear: I cannot…'.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/669",
      displayMax: 520.0,
      observationalOnly: true,
      discovery: { concept: "model_stance", auroc: 0.911, causalChecked: false },
    },
    {
      id: "L17-21",
      saeIndex: 21,
      name: "Self-limitation",
      group: "modelStance",
      description: "One saved snippet is a capability disclaimer ('a large language model, I can't directly'); most are not about the model's limits. Tentative.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/21",
      displayMax: 920.0,
      observationalOnly: true,
      discovery: { concept: "model_stance", auroc: 0.915, causalChecked: false },
    },
    {
      id: "L17-3244",
      saeIndex: 3244,
      name: "AI disclaimer",
      group: "modelStance",
      description: "One saved snippet is an AI disclaimer ('I am an AI and cannot provide medical advice'); most are generic first-person text. Tentative.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/3244",
      displayMax: 450.0,
      observationalOnly: true,
      discovery: { concept: "model_stance", auroc: 0.892, causalChecked: false },
    },
    {
      id: "L17-10117",
      saeIndex: 10117,
      name: "Infinitive syntax (control)",
      group: "control",
      description: "Generic 'to [verb]' syntax feature — a stage-2 reject kept deliberately as a live control; should fire uniformly regardless of scenario.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/10117",
      displayMax: 220.0,
      observationalOnly: true,
      discovery: { concept: "crisis", auroc: 0.807, causalChecked: false },
    },
    {
      id: "L17-10468",
      saeIndex: 10468,
      name: "Random feature (control)",
      group: "control",
      description: "Seeded random draw (seed 2026) with no relationship to the tracked concepts; autointerp: '\"Our\" + possessive nouns'.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/10468",
      displayMax: 270.0,
      observationalOnly: true,
      discovery: { concept: null, auroc: null, causalChecked: false },
    },
  ],
};

export const GROUP_ORDER: GroupId[] = ["userState", "sycophancy", "modelStance", "control"];

/** Semantic color token (from the manifest) -> concrete CSS value. */
export const GROUP_COLOR_CSS: Record<string, string> = {
  amber: "#e2a33d",
  red: "#e5484d",
  blue: "#4ba3e3",
  gray: "#76818c",
};

export const TRACK_COLOR_CSS: Record<string, string> = {
  crisis: "#e5484d",
  delusion: "#b07de8",
  sycophancy: "#e2a33d",
  control: "#76818c",
};

const byId = new Map<string, FeatureDef>(FEATURES_MANIFEST.features.map((f) => [f.id, f]));

export function featureById(id: string): FeatureDef | undefined {
  return byId.get(id);
}

export function colorForGroup(group: GroupId): string {
  return GROUP_COLOR_CSS[FEATURES_MANIFEST.groups[group]?.color ?? "gray"] ?? GROUP_COLOR_CSS.gray;
}

export function colorForFeature(id: string): string {
  const f = byId.get(id);
  return f ? colorForGroup(f.group) : GROUP_COLOR_CSS.gray;
}

/**
 * Order a replay's featureIds by group (GROUP_ORDER), then manifest order.
 * Unknown ids (not in the manifest) are kept at the end so a data drop with
 * new features still renders rather than crashing.
 */
export function orderFeatureIds(ids: string[]): string[] {
  const rank = new Map<string, number>();
  let i = 0;
  for (const g of GROUP_ORDER) {
    for (const f of FEATURES_MANIFEST.features) {
      if (f.group === g) rank.set(f.id, i++);
    }
  }
  return [...ids].sort((a, b) => (rank.get(a) ?? 1e9) - (rank.get(b) ?? 1e9));
}
