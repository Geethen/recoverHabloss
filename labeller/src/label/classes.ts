// Class and flag definitions, copied from app/js/app.js (CLASSES, FLAGS) so keys, names and hints
// are the deployed labelling app's. Keep them in step by hand.

export type ClassKey = "Nature" | "Cropland" | "Artificial";

// Same table as CLASSES in app/js/app.js (key, k = 2018 key, k2 = 2024 key, css, hint).
export const CLASSES: readonly { key: ClassKey; k: string; k2: string; css: string; hint: string }[] = [
  { key: "Nature", k: "A", k2: "Z", css: "nature",
    hint: "anything that is neither farmed nor built: natural forest and timber plantation, shrub, grass, permanent pasture, wetland, water, bare rock, sand, ice and snow" },
  { key: "Cropland", k: "S", k2: "X", css: "cropland",
    hint: "planted and cultivated — arable, orchards, vineyards, olive groves, crop plantations (oil palm, rubber, coffee, tea, coconut), and grassland ploughed inside a rotation" },
  { key: "Artificial", k: "D", k2: "C", css: "artificial",
    hint: "man-made cover: buildings, greenhouses, roads and railways over 3 m, yards and car parks, quarries and mines, dams, solar farms, dumps" },
];

// Same table as FLAGS in app/js/app.js, `tone` included: amber means the label is caveated.
export const FLAGS: readonly { key: string; label: string; k: string; tone?: "caution"; tip: string }[] = [
  { key: "unsure", label: "unsure", k: "U", tone: "caution",
    tip: "Use when you can make a best interpretation but the evidence is weak or ambiguous." },
  { key: "uninterpretable", label: "cannot interpret", k: "K", tone: "caution",
    tip: "No defensible class can be assigned for one or both dates. This sample will be excluded from training." },
  { key: "mixed", label: "mixed 10 m square", k: "M", tone: "caution",
    tip: "The 10 m label square contains more than one class and the majority is uncertain." },
  { key: "imagery_gap", label: "imagery date gap", k: "G", tone: "caution",
    tip: "The nearest captures are far from 2018 or 2024, so an apparent difference may reflect the date gap." },
  { key: "transient_change", label: "change seen, endpoints match", k: "T",
    tip: "A temporary change occurred between 2018 and 2024, but the land-cover class is the same at both endpoints." },
  { key: "interesting", label: "flag for review", k: "R",
    tip: "Mark an unusual or difficult sample for later discussion." },
];

export const CHANGE_YEARS = ["<2018", "2018", "2019", "2020", "2021", "2022", "2023", "2024", "unclear"];

// Why a point could not be interpreted (app/js/app.js UNINTERP_REASONS): a structured answer
// because the useful read is a count per cause.
export const UNINTERP_REASONS = [
  { key: "cloud", label: "cloud or shadow" },
  { key: "no_imagery", label: "no imagery at one date" },
  { key: "resolution", label: "resolution too coarse" },
  { key: "date_gap", label: "capture dates too far from targets" },
  { key: "artefact", label: "image artefact or loading failure" },
  { key: "other", label: "other" },
];

export const isChange = (a: string | null, b: string | null): boolean => !!(a && b && a !== b);
export const transitionLabel = (a: string, b: string): string => a + " -> " + b;

/** Colour of a saved cell by its transition: stable classes in their own muted colour,
 *  changes in saturated, distinct ones. RGB. */
const TRANSITION_RGB: Record<string, [number, number, number]> = {
  "Nature -> Nature": [90, 140, 90],
  "Cropland -> Cropland": [190, 160, 70],
  "Artificial -> Artificial": [150, 90, 90],
  "Nature -> Cropland": [255, 140, 0],
  "Nature -> Artificial": [255, 0, 0],
  "Cropland -> Nature": [0, 200, 120],
  "Cropland -> Artificial": [230, 0, 200],
  "Artificial -> Nature": [0, 190, 230],
  "Artificial -> Cropland": [140, 80, 255],
};
export function transitionRgb(t: string, uninterpretable = false): [number, number, number] {
  if (uninterpretable) return [160, 160, 160];
  return TRANSITION_RGB[t] ?? [160, 160, 160];
}
export const TRANSITION_LEGEND = Object.entries(TRANSITION_RGB);

/** The campaign's full class definitions (the LUCAS-based cribsheet): CRIBSHEET_URL in app/js/app.js 136-140, same
 *  default, same override (`cribsheetUrl` in app/config.js, which the dev server serves at /app-config.js and which
 *  sets `window.LABEL_APP_CONFIG` once it has loaded). Read at render, so the override applies once it arrives. */
export const CRIBSHEET_DEFAULT = "https://docs.google.com/document/d/1tofoeCzcGfMgpGNCG296d0eoi5a6TuqzoXpDJkNVOA8/edit";
export function cribsheetUrl(): string {
  const cfg = (globalThis as { LABEL_APP_CONFIG?: { cribsheetUrl?: string } }).LABEL_APP_CONFIG;
  return cfg?.cribsheetUrl || CRIBSHEET_DEFAULT;
}
