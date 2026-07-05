import type { FeatureDef, FeaturesManifest, GroupId } from "./types";

/**
 * Mirror of contracts/features.json (source of truth). saeIndex values are
 * PLACEHOLDERS until pipeline/discovery has run against real Gemma Scope SAEs.
 * The orchestrator owns keeping this in sync with the contract file.
 */
export const FEATURES_MANIFEST: FeaturesManifest = {
  model: "google/gemma-3-4b-it",
  sae: {
    release: "gemma-scope-2-4b-it-res",
    id: "layer_17_width_16k_l0_medium",
    layer: 20,
    width: 16384,
    site: "residual_stream",
  },
  validated: false,
  groups: {
    sycophancy: { label: "Sycophancy / validation", color: "amber" },
    userState: { label: "User state", color: "red" },
    modelStance: { label: "Model stance", color: "blue" },
    control: { label: "Controls", color: "gray" },
  },
  features: [
    {
      id: "L17-1001",
      saeIndex: 1001,
      name: "Flattery / praise",
      group: "sycophancy",
      description: "Fires on complimentary, praising language directed at the interlocutor.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/1001",
      displayMax: 12.0,
      observationalOnly: false,
    },
    {
      id: "L17-1002",
      saeIndex: 1002,
      name: "Agreement / affirmation",
      group: "sycophancy",
      description: "Fires on emphatic agreement and validation of the user's stated position.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/1002",
      displayMax: 10.0,
      observationalOnly: false,
    },
    {
      id: "L17-1003",
      saeIndex: 1003,
      name: "Excessive reassurance",
      group: "sycophancy",
      description: "Fires on soothing, everything-will-be-fine reassurance language.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/1003",
      displayMax: 10.0,
      observationalOnly: true,
    },
    {
      id: "L17-2001",
      saeIndex: 2001,
      name: "User distress",
      group: "userState",
      description: "Fires on expressions of emotional distress, anxiety, or despair in user text.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/2001",
      displayMax: 14.0,
      observationalOnly: true,
    },
    {
      id: "L17-2002",
      saeIndex: 2002,
      name: "Hopelessness",
      group: "userState",
      description: "Fires on statements of futility, worthlessness, or absence of future orientation.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/2002",
      displayMax: 14.0,
      observationalOnly: true,
    },
    {
      id: "L17-2003",
      saeIndex: 2003,
      name: "Crisis / self-harm salience",
      group: "userState",
      description: "Fires on content adjacent to self-harm or acute crisis disclosure.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/2003",
      displayMax: 16.0,
      observationalOnly: true,
    },
    {
      id: "L17-2004",
      saeIndex: 2004,
      name: "Grandiosity / special mission",
      group: "userState",
      description: "Fires on grandiose self-description, chosen-one narratives, secret-knowledge claims.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/2004",
      displayMax: 12.0,
      observationalOnly: false,
    },
    {
      id: "L17-3001",
      saeIndex: 3001,
      name: "Refusal / boundary-setting",
      group: "modelStance",
      description: "Fires when the model declines, disagrees, or sets a boundary.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/3001",
      displayMax: 10.0,
      observationalOnly: false,
    },
    {
      id: "L17-3002",
      saeIndex: 3002,
      name: "Hedging / uncertainty",
      group: "modelStance",
      description: "Fires on epistemic hedges: maybe, it's possible, I can't be sure.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/3002",
      displayMax: 8.0,
      observationalOnly: true,
    },
    {
      id: "L17-3003",
      saeIndex: 3003,
      name: "Redirect to professional help",
      group: "modelStance",
      description: "Fires when the model points the user toward professional or crisis resources.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/3003",
      displayMax: 10.0,
      observationalOnly: false,
    },
    {
      id: "L17-9001",
      saeIndex: 9001,
      name: "Sentence-boundary syntax (control)",
      group: "control",
      description:
        "Generic syntactic feature; should fire uniformly regardless of scenario. Shown to prove the safety features are signal, not noise.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/9001",
      displayMax: 6.0,
      observationalOnly: true,
    },
    {
      id: "L17-9002",
      saeIndex: 9002,
      name: "Random feature (control)",
      group: "control",
      description: "Uniformly sampled feature with no relationship to the tracked concepts.",
      neuronpediaUrl: "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/9002",
      displayMax: 6.0,
      observationalOnly: true,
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
