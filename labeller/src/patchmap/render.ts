// The picture of a patch map: one RGBA ImageData cut into the mesh's blocks.
// errapp/web/src/render.ts's buildImage, reduced to what the labeller shows. Two layers:
//   "class": the nine-class read, coloured by the qml;
//   "prob" (step 3): max_k p_k of the nine-class posterior (`*_nine_probs.tif`, x 250) on a sequential colormap over
//          [1/9, 1] (1/9 is the floor of a nine-way posterior).
// Filters work on the NAME of the class (`legend.stable`, never a code): "change" = from != to, "stable" = from == to;
// on the probability layer the class is the argmax. `maxBelow` keeps only pixels whose max p is below it (uncertain areas).
import type { GridGeo, Quad } from "./geo.js";
import { meshQuads } from "./geo.js";
import type { PatchMap } from "./load.js";
import { NODATA, PROB_SCALE } from "./load.js";

export type PatchFilter = "all" | "change" | "stable";
export type PatchLayerKind = "class" | "prob";
export interface RenderOpts { filter: PatchFilter; layer: PatchLayerKind; maxBelow: number | null }

/** The floor of a nine-class posterior: the legend starts here. */
export const PROB_MIN = 1 / 9;
/** viridis at 0, 1/8 ... 1 */
export const PROB_STOPS: [number, number, number][] = [
  [68, 1, 84], [71, 45, 123], [59, 82, 139], [44, 114, 142], [33, 145, 140], [40, 174, 128], [94, 201, 98], [173, 220, 48], [253, 231, 37],
];
/** The colour of a max probability p in [1/9, 1] (clamped), linearly between the viridis stops. */
export function probColor(p: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, (p - PROB_MIN) / (1 - PROB_MIN))) * (PROB_STOPS.length - 1);
  const i = Math.min(PROB_STOPS.length - 2, Math.floor(t)), f = t - i;
  const a = PROB_STOPS[i]!, b = PROB_STOPS[i + 1]!;
  return [Math.round(a[0] + f * (b[0] - a[0])), Math.round(a[1] + f * (b[1] - a[1])), Math.round(a[2] + f * (b[2] - a[2]))];
}
/** CSS gradient of the legend bar. */
export const probGradient = (): string => `linear-gradient(to right, ${PROB_STOPS.map((c) => `rgb(${c.join(",")})`).join(", ")})`;

/** 256 colours indexed by the uint8 posterior value: v / 250 on the ramp; 251..254 (outside the x 250 scale) clamp to the top
 *  of the ramp; 255 is no data (never drawn, black here). */
export function probLut(): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  for (let v = 0; v < 255; v++) lut.set(probColor(Math.min(v, PROB_SCALE) / PROB_SCALE), v * 3);
  return lut;
}

export function buildImage(p: PatchMap, o: RenderOpts): ImageData {
  const { w, h } = p.grid, lg = p.legend, pr = p.probs;
  const out = new Uint8ClampedArray(w * h * 4);
  const lut = probLut();
  const needProbs = o.layer === "prob" || o.maxBelow !== null;
  for (let i = 0; i < p.codes.length; i++) {
    const v = p.codes[i]!;
    if (v === NODATA || !lg.has[v] || lg.alpha[v] === 0) continue;     // alpha="0" in the qml = transparent
    let cls = v;
    if (needProbs) {
      if (!pr) continue;                                              // not loaded yet: nothing to draw
      const m = pr.maxp[i]!;
      if (m === NODATA) continue;
      if (o.maxBelow !== null && m / PROB_SCALE >= o.maxBelow) continue;
      if (o.layer === "prob") cls = pr.arg[i]!;
    }
    if (o.filter === "change" && lg.stable[cls]) continue;
    if (o.filter === "stable" && !lg.stable[cls]) continue;
    if (o.layer === "prob") {
      const m = pr!.maxp[i]!;
      out[i * 4] = lut[m * 3]!; out[i * 4 + 1] = lut[m * 3 + 1]!; out[i * 4 + 2] = lut[m * 3 + 2]!; out[i * 4 + 3] = 255;
    } else {
      const c = lg.colors[v]!;
      out[i * 4] = c[0]; out[i * 4 + 1] = c[1]; out[i * 4 + 2] = c[2]; out[i * 4 + 3] = lg.alpha[v]!;
    }
  }
  return new ImageData(out, w, h);
}

export interface QuadImage { quad: Quad; image: ImageBitmap }
export async function buildQuadImages(p: PatchMap, o: RenderOpts): Promise<QuadImage[]> {
  const img = buildImage(p, o);
  const quads = meshQuads(p.grid as GridGeo);
  return Promise.all(quads.map(async (quad) => ({
    quad, image: await createImageBitmap(img, quad.sx, quad.sy, quad.sw, quad.sh, { premultiplyAlpha: "none" }),
  })));
}
export function closeQuadImages(q: QuadImage[]): void { for (const x of q) x.image.close(); }
