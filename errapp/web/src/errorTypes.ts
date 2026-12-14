// Per-cell error type of the model's nine-class read against the judged label. Pure; the same
// function is src/error_types.py, and tests/test_errapp_marks.py ties the two on all 81 pairs.
// Classes are "<from> -> <to>" names (the legend's names, never code positions); stable = both ends equal.
export const ERROR_TYPES = ["correct", "false_change", "missed_change", "wrong_stable_class", "wrong_change_type"] as const;
export type ErrorType = (typeof ERROR_TYPES)[number];

export function isStableName(name: string): boolean {
  const [a, b] = name.split("->").map((s) => s.trim());
  return a === b;
}

export function errorType(model: string, truth: string): ErrorType {
  if (model === truth) return "correct";
  const ms = isStableName(model), ts = isStableName(truth);
  if (ms && ts) return "wrong_stable_class";      // e.g. Artificial -> Artificial read as Cropland -> Cropland
  if (ts) return "false_change";                  // the model says change, the truth is stable
  if (ms) return "missed_change";
  return "wrong_change_type";
}

/** The most common type; a tie goes to the first in ERROR_TYPES order (Python's `majority` is the same). */
export function majorityType(counts: ArrayLike<number>): ErrorType {
  let best = 0;
  for (let k = 1; k < ERROR_TYPES.length; k++) if (counts[k] > counts[best]) best = k;
  return ERROR_TYPES[best];
}
