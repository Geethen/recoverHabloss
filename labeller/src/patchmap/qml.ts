// The legend of a nine-class map, read from its `.qml` sidecar and from NOTHING else.
//
// CLAUDE.md: class codes follow the SORTED class list, never the palette order, and "getting this wrong
// once counted stable Vegetation as change". The qml is the only place the code -> label pairing is
// written, so the codes, the names and the colours all come from its `<paletteEntry value= label= color=>`
// rows. Nothing here knows that code 8 is "Nature -> Nature"; `stable` is decided from the NAME
// ("<from> -> <to>", equal ends), as errapp's isStable does, never from a code position.
//
// The qml is XML: attribute values may be entity-escaped (QGIS writes `label="A -&gt; B"`), a label may
// contain `>` or the text `value=`, and `alpha="0"` means transparent. Entries are tokenised (a tag ends at
// the first `>` OUTSIDE a quoted value) and attributes are consumed one after another, so one attribute's
// value can never be read as another attribute.
export interface Legend {
  /** names[code], "" where the qml has no entry for the code */
  names: string[];
  /** colours[code] = [r, g, b], [0, 0, 0] where there is no entry */
  colors: [number, number, number][];
  /** alpha[code] = 0..255 from the qml (255 where there is no entry) */
  alpha: number[];
  /** has[code] = the qml names this code */
  has: boolean[];
  /** stable[code] = both ends of the name are equal */
  stable: boolean[];
}

const ENT: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'" };
export const decodeEntities = (s: string): string =>
  s.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (m, e: string) => {
    if (e[0] === "#") {
      const c = e[1]!.toLowerCase() === "x" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
      return Number.isFinite(c) ? String.fromCodePoint(c) : m;
    }
    return ENT[e.toLowerCase()] ?? m;
  });

/** The attributes of one tag, in order, each value consumed whole. */
export function parseAttrs(tag: string): Record<string, string> {
  const out: Record<string, string> = {};
  const re = /\s*([^\s=/>"']+)\s*=\s*(?:"([^"]*)"|'([^']*)')/y;
  re.lastIndex = tag.search(/\s/);
  if (re.lastIndex < 0) return out;
  for (let m = re.exec(tag); m; m = re.exec(tag)) out[m[1]!] = decodeEntities(m[2] ?? m[3] ?? "");
  return out;
}

export const isStableName = (name: string): boolean => {
  const [a, b] = name.split("->").map((s) => s.trim());
  return a !== undefined && a === b;
};

export function parseQml(text: string): Legend {
  const names: string[] = Array(256).fill(""), colors: [number, number, number][] = Array.from({ length: 256 }, () => [0, 0, 0]);
  const alpha: number[] = Array(256).fill(255), has: boolean[] = Array(256).fill(false), stable: boolean[] = Array(256).fill(false);
  let n = 0;
  // a tag ends at the first ">" that is OUTSIDE a quoted attribute value
  for (const m of text.matchAll(/<paletteEntry\b(?:[^>"']|"[^"]*"|'[^']*')*>/g)) {
    const a = parseAttrs(m[0]);
    if (a.value === undefined || a.value.trim() === "" || a.label === undefined || a.color === undefined) continue;
    const code = Number(a.value);
    if (!Number.isInteger(code) || code < 0 || code > 255) continue;
    const hex = /^#?([0-9a-f]{6})/i.exec(a.color);
    if (!hex) continue;
    const v = parseInt(hex[1]!, 16);
    const al = a.alpha === undefined || a.alpha.trim() === "" ? 255 : Number(a.alpha);
    names[code] = a.label; colors[code] = [(v >> 16) & 255, (v >> 8) & 255, v & 255];
    alpha[code] = Number.isFinite(al) ? Math.max(0, Math.min(255, al)) : 255;
    has[code] = true;
    stable[code] = isStableName(a.label);
    n++;
  }
  if (n === 0) throw new Error("the .qml has no <paletteEntry> rows: no legend, no map");
  return { names, colors, alpha, has, stable };
}
