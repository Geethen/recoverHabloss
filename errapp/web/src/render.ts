import type { Legend } from "./api";
import type { TileData } from "./tileData";

export type Read = "9" | "4";
export const NODATA = 255;
export const DIM_ALPHA = 0.3;      // stable classes at 30% of the overlay opacity when "dim stable" is on

export function namesOf(lg: Legend, read: Read) { return read === "9" ? lg.nine : lg.four; }

/** Stable = the nine-class label's two ends are the same ("A -> A"); by NAME, never code position
 * or palette order. (The four-class names are only used for the legend's dimming hint.) */
export function isStable(name: string, read: Read): boolean {
  if (read === "4") return name.startsWith("Stable") || name.startsWith("Other");
  const [a, b] = name.split("->").map((s) => s.trim());
  return a === b;
}

/** The RGBA picture of a tile. "Change" is always the **nine-class** code (from != to), whichever read
 * is shown, so a Cropland -> Artificial pixel never vanishes in the four-class view: it is drawn in its
 * four-class colour. Stable pixels are hidden (change only), dimmed (default) or opaque. 255 = nodata. */
export function buildImage(td: TileData, lg: Legend, read: Read, changeOnly: boolean, dimStable: boolean): ImageData {
  const nine = td.bands[0], band = td.bands[read === "9" ? 0 : 1];
  const stable9 = new Uint8Array(256);
  for (const [code, name] of Object.entries(lg.nine.codes)) stable9[Number(code)] = isStable(name, "9") ? 1 : 0;
  const { codes, colors } = namesOf(lg, read);
  const rgb = new Uint8ClampedArray(256 * 3), has = new Uint8Array(256);
  for (const [code, name] of Object.entries(codes)) {
    const c = colors[name];
    if (c) { rgb.set([c[0], c[1], c[2]], Number(code) * 3); has[Number(code)] = 1; }
  }
  const dimA = Math.round(255 * DIM_ALPHA);
  const out = new Uint8ClampedArray(td.w * td.h * 4);
  for (let i = 0; i < band.length; i++) {
    const v = band[i], c9 = nine[i];
    if (v === NODATA || c9 === NODATA || !has[v]) continue;
    const stable = stable9[c9] === 1;
    if (stable && changeOnly) continue;
    out[i * 4] = rgb[v * 3]; out[i * 4 + 1] = rgb[v * 3 + 1]; out[i * 4 + 2] = rgb[v * 3 + 2];
    out[i * 4 + 3] = stable && dimStable ? dimA : 255;
  }
  return new ImageData(out, td.w, td.h);
}
