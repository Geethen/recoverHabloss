// Per-cell error type of the model's nine-class read against the judged label. COPIED from
// errapp/web/src/errorTypes.ts, which is the TypeScript twin of src/error_types.py;
// tests/test_labeller_step2.py runs THIS file against the Python on all 81 (model, truth) pairs, exactly as
// tests/test_errapp_marks.py does for errapp's. Classes are "<from> -> <to>" names (the legend's names,
// never code positions); stable = both ends equal.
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
  for (let k = 1; k < ERROR_TYPES.length; k++) if ((counts[k] ?? 0) > (counts[best] ?? 0)) best = k;
  return ERROR_TYPES[best]!;
}
