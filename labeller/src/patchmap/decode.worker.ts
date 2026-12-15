// The decode worker: a patch map's GeoTIFFs are inflated and their posterior's max / arg-max computed here, off the
// main thread, so the map and the panels keep responding while a patch or its probabilities come in (load.ts posts
// the bytes; it decodes on the main thread itself if this worker cannot start).
import { decodePatch, decodeProbs } from "./decode.js";
import type { IndexEntry, PatchMap } from "./load.js";

type Msg =
  | { id: number; kind: "patch"; entry: IndexEntry; tif: ArrayBuffer; qml: string }
  | { id: number; kind: "probs"; p: Pick<PatchMap, "entry" | "grid" | "legend" | "codes">; tif: ArrayBuffer };
const post = (m: unknown, transfer: ArrayBufferLike[] = []) =>
  (self as unknown as { postMessage(m: unknown, t: Transferable[]): void }).postMessage(m, [...new Set(transfer)] as Transferable[]);

self.onmessage = async (ev: MessageEvent<Msg>) => {
  const m = ev.data;
  try {
    if (m.kind === "patch") {
      const { grid, codes, legend, bounds } = await decodePatch(m.entry, m.tif, m.qml);
      post({ id: m.id, grid, codes, legend, bounds }, [codes.buffer]);
    } else {
      const probs = await decodeProbs(m.p as PatchMap, m.tif);
      post({ id: m.id, probs }, [...probs.bands.map((b) => b.buffer), probs.maxp.buffer, probs.arg.buffer]);
    }
  } catch (e) {
    post({ id: m.id, error: (e as Error).message });
  }
};
