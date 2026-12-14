import { useCallback, useEffect, useState } from "react";

export type Status = "unreviewed" | "in_progress" | "done" | "skipped";
const KEY = "errapp.status.v1", ADHOC = "errapp.adhoc.v1", SEEN = "errapp.seen.v1";

/** Parse localStorage defensively: absent, unparsable, "null" or of the wrong shape all give `init`. */
function load<T extends object>(k: string, init: T): T {
  try {
    const v: unknown = JSON.parse(localStorage.getItem(k) ?? "null");
    if (v === null || typeof v !== "object" || Array.isArray(v) !== Array.isArray(init)) return init;
    return v as T;
  } catch { return init; }
}
function save(k: string, v: unknown) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } }

/** A persisted state whose setter is referentially stable (it is a useState setter). */
export function usePersisted<T extends object>(key: string, init: T): [T, (f: (p: T) => T) => void] {
  const [v, setV] = useState<T>(() => load(key, init));
  useEffect(() => save(key, v), [key, v]);
  const set = useCallback((f: (p: T) => T) => setV(f), []);
  return [v, set];
}
const NO_STATUS: Record<string, Status> = {}, NO_ADHOC: { patch_id: string; tile: string }[] = [], NO_SEEN: Record<string, number[]> = {};
export const useStatuses = () => usePersisted<Record<string, Status>>(KEY, NO_STATUS);
export const useAdhoc = () => usePersisted<{ patch_id: string; tile: string }[]>(ADHOC, NO_ADHOC);
export const useSeen = () => usePersisted<Record<string, number[]>>(SEEN, NO_SEEN);
