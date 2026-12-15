// The patch picker: choose one of the H_p13a05 nine-class maps found on disk (/maps/index.json, a glob on
// the server) and a seed block, and the map flies to its bounds and draws it. Everything it shows about
// the classes (names, colours) comes from the map's .qml, never from a hard-coded legend.
import { Button, Checkbox, chakra, HStack, NativeSelect, SegmentGroup, Stack, Text } from "@chakra-ui/react";
import { useEffect, useRef, useState } from "react";
import { canViewFolders, connectDrive, connectedRoot, driveName, folderPath, inferenceName, inferencePath, listMapFolders, mapLimit,
  openFolder, QUICK_FOLDERS, refuseOutsideInference, rememberedButAsleep, viewFolder } from "../patchmap/folders.js";
import { relativePath, setRelativePath } from "../layers/local-mosaic.js";
import { clearFileCache } from "../patchmap/filecache.js";
import type { MosaicMeta } from "../layers/imagery.js";

/** The files under folders dropped from the file manager, with their paths kept (as webkitRelativePath is for a pick).
 *  Folders are listed first; the files (a round trip to the share each) are then fetched MAX_PARALLEL at a time. */
async function droppedFiles(dt: DataTransfer): Promise<File[]> {
  const entries: FileSystemFileEntry[] = [];
  const walk = async (entry: FileSystemEntry): Promise<void> => {
    if (entry.isFile) { entries.push(entry as FileSystemFileEntry); return; }
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    const subs: Promise<void>[] = [];
    for (;;) {                                                   // readEntries returns at most ~100 per call
      const batch = await new Promise<FileSystemEntry[]>((ok, bad) => reader.readEntries(ok, bad));
      if (!batch.length) break;
      for (const e of batch) subs.push(walk(e));
    }
    await Promise.all(subs);
  };
  // the entries must be taken while the drop event is current: after the first await, DataTransfer is emptied
  const roots = [...dt.items].map((it) => it.webkitGetAsEntry()).filter((e): e is FileSystemEntry => !!e);
  await Promise.all(roots.map(walk));
  return mapLimit(entries, async (entry) => {
    const f = await new Promise<File>((ok, bad) => entry.file(ok, bad));
    setRelativePath(f, entry.fullPath.replace(/^\//, ""));
    return f;
  });
}
import { Field } from "../shared/index.js";
import type { IndexEntry, PatchMap } from "../patchmap/load.js";
import type { BlendStyle, PatchLayerKind } from "../patchmap/render.js";
import { blendGradient, PROB_MIN, probGradient } from "../patchmap/render.js";

/** The run folders opened by one pick, shown together in the strip (App.tsx). */
export type PatchSet = { key: string; label: string; runs: string[] };

export type PatchPickerProps = {
  index: IndexEntry[] | null;
  /** the patches of the current set, in the Patch list (null: every patch in `index`) */
  patchNames?: string[] | null;
  /** the opened sets and the current one: a Set list when there are several */
  sets?: PatchSet[];
  set?: string | null;
  onSet?: (key: string) => void;
  /** index load error, if any */
  indexError: string | null;
  /** no /maps/ server (the published site): offer the folder picker instead of the server's list */
  noServer: boolean;
  /** the files of a folder the user picked (patchmap/local.ts) */
  onPickFolder: (files: File[]) => void;
  /** "Label only these classes": the classes of the loaded maps, the picked ones, and whether a mask is being read */
  classOptions: { label: string; rgb: [number, number, number] }[];
  classPick: string[];
  onClassPick: (labels: string[]) => void;
  classBusy: boolean;
  entry: IndexEntry | null;
  patch: PatchMap | null;
  status: string;
  opacity: number;
  changeOnly: boolean;
  /** step 3: only the classes whose two ends are equal. Mutually exclusive with `changeOnly`. */
  stableOnly: boolean;
  visible: boolean;
  /** no loaded map (the patch, or a shown country map) has probabilities: the probability layers and the
   *  low-confidence filter are off */
  noProbs: boolean;
  /** a country-map tile failed to draw: the reason, shown in the Display panel */
  mosaicError?: string | null;
  /** how many country maps are drawn: the Display options apply to them as well */
  mosaicCount: number;
  /** the country maps opened from folders (product, which are shown, opacity, the cell readout); null = none */
  mosaic: MosaicMeta | null;
  onMosaicView: (v: { on?: boolean; product?: string; show?: [string, boolean]; opacity?: number }) => void;
  /** the classes in each drawn map's posterior (9 or 4): 1/K is where its probability ramp starts */
  probClasses: number[];
  /** step 3: which layer of the patch is drawn */
  layer: PatchLayerKind;
  onLayer: (l: PatchLayerKind) => void;
  /** the "Class × confidence" layer's style */
  blend: BlendStyle;
  onBlend: (b: BlendStyle) => void;
  /** step 3: "show only where max p < t" (null = off) */
  lowConf: number | null;
  onLowConf: (t: number | null) => void;
  onPick: (entry: IndexEntry | null) => void;
  onOpacity: (v: number) => void;
  onChangeOnly: (v: boolean) => void;
  onStableOnly: (v: boolean) => void;
  onVisible: (v: boolean) => void;
  /** comparison runs: the served block has a map of this patch, so "differs from it" can be offered */
  diffAvailable: boolean;
  diffOn: boolean;
  onDiff: (v: boolean) => void;
  /** how many cells differ (or why nothing is compared) */
  diffNote: string;
  servedBlock: string;
};

export function PatchPicker(p: PatchPickerProps) {
  const patches = p.patchNames ?? [...new Set((p.index ?? []).map((m) => m.patch))];
  const blocks = (patch: string) => (p.index ?? []).filter((m) => m.patch === patch).map((m) => m.block);
  const cur = p.entry?.patch ?? "";
  const pick = (patch: string, block?: string) => {
    if (!patch) { p.onPick(null); return; }
    const opts = (p.index ?? []).filter((m) => m.patch === patch);
    p.onPick(opts.find((m) => m.block === block) ?? opts[0] ?? null);
  };
  const anyMap = !!p.index?.length || !!p.mosaic;
  const hasPatches = !p.noServer || patches.length > 0;
  return (
    <Stack gap="2" data-testid="patch-picker">
      {p.noServer && <FolderChooser onPickFolder={p.onPickFolder} any={anyMap} />}
      <Text fontSize="xs" color="var(--muted)" data-testid="patch-status" display={p.status ? undefined : "none"}>{p.status}</Text>
      {p.indexError && <Text fontSize="xs" color="var(--err)">Could not list the maps: {p.indexError}</Text>}
      {p.index && p.index.length === 0 && !p.noServer && <Text fontSize="xs" color="var(--muted)">No nine-class maps found in data/inference.</Text>}
      {p.mosaic && <CountryMaps {...p} m={p.mosaic} />}
      {hasPatches && (
        <Stack gap="1.5" data-testid="patch-maps" borderWidth="1px" borderColor="var(--line-strong)" borderRadius="6px" p="2">
          {(p.sets?.length ?? 0) > 1 && (
            <Field label="Set">
              <NativeSelect.Root size="sm">
                <NativeSelect.Field data-testid="set-select" value={p.set ?? ""}
                  onChange={(e) => { p.onSet?.(e.target.value); e.target.blur(); }}>
                  {p.sets!.map((x) => <option key={x.key} value={x.key}>{x.label}</option>)}
                </NativeSelect.Field>
                <NativeSelect.Indicator />
              </NativeSelect.Root>
            </Field>
          )}
          {(!p.noServer || patches.length > 0) && <HStack gap="2" alignItems="flex-end">
            <Field label="Patch">
              <NativeSelect.Root size="sm">
                <NativeSelect.Field data-testid="patch-select" value={cur}
                  onChange={(e) => { pick(e.target.value, p.entry?.block); e.target.blur(); }}>
                  <option value="">none</option>
                  {patches.map((n) => <option key={n} value={n}>{n}</option>)}
                </NativeSelect.Field>
                <NativeSelect.Indicator />
              </NativeSelect.Root>
            </Field>
            <Field label="Seed block">
              <NativeSelect.Root size="sm" minW="28" disabled={!cur}>
                <NativeSelect.Field data-testid="block-select" value={p.entry?.block ?? ""}
                  onChange={(e) => { pick(cur, e.target.value); e.target.blur(); }}>
                  {cur ? blocks(cur).map((b) => <option key={b} value={b}>{b}</option>) : <option value="">-</option>}
                </NativeSelect.Field>
                <NativeSelect.Indicator />
              </NativeSelect.Root>
            </Field>
          </HStack>}
          {p.index && p.index.length > 0 && !p.entry && (
            <Text fontSize="xs" color="var(--muted)" data-testid="patch-hint">
              {p.index.length > 0 ? `${patches.length} patch maps are open: choose one in the Patch list above to draw it.` : ""}
            </Text>
          )}
          {p.patch && (
            <>
              <Checkbox.Root size="sm" checked={p.visible} onCheckedChange={(d) => p.onVisible(!!d.checked)}>
                <Checkbox.HiddenInput data-testid="patch-visible" />
                <Checkbox.Control />
                <Checkbox.Label>Show the patch map</Checkbox.Label>
              </Checkbox.Root>
              {p.diffAvailable && (
                <Checkbox.Root size="sm" checked={p.diffOn} onCheckedChange={(d) => p.onDiff(!!d.checked)}>
                  <Checkbox.HiddenInput data-testid="patch-diff" />
                  <Checkbox.Control />
                  <Checkbox.Label>Only where it differs from {p.servedBlock}{p.diffOn && p.diffNote ? <chakra.span data-testid="patch-diff-note" color="fg.muted"> — {p.diffNote}</chakra.span> : null}</Checkbox.Label>
                </Checkbox.Root>
              )}
              <Field label={<span className="cp-lab" style={{ width: "100%" }}><span className="name">Patch map opacity</span><output className="val">{Math.round(p.opacity * 100)}%</output></span>}>
                <input type="range" min={0} max={100} value={Math.round(p.opacity * 100)} data-testid="patch-opacity"
                  onChange={(e) => p.onOpacity(Number(e.target.value) / 100)} style={{ width: "100%" }} />
              </Field>
            </>
          )}
        </Stack>
      )}
      {(p.patch || p.mosaicCount > 0) && <DisplayOptions {...p} />}
      {p.classOptions.length > 0 && <ClassMask {...p} />}
    </Stack>
  );
}

/** How the loaded maps are drawn: one set of options for the patch map AND the country maps (the country maps take
 *  them through imagery.ts `setMosaicDisplay`). The layers and filters of the step-3 patch viewer. */
function DisplayOptions(p: PatchPickerProps) {
  const what = p.patch && p.mosaicCount ? "patch and country maps" : p.patch ? "patch map" : `country map${p.mosaicCount > 1 ? "s" : ""}`;
  return (
    <Stack gap="1.5" data-testid="map-display" borderWidth="1px" borderColor="var(--line-strong)" borderRadius="6px" p="2">
      <Text fontSize="xs" fontWeight="600">Display <chakra.span fontWeight="400" color="var(--muted)">(the {what})</chakra.span></Text>
      {p.mosaicError && <Text fontSize="xs" color="var(--bad, #b42318)" data-testid="map-error">Country map: {p.mosaicError}</Text>}
      <Field label="Layer">
        <SegmentGroup.Root size="xs" value={p.layer} data-testid="patch-layer"
          onValueChange={(d) => { if (d.value) p.onLayer(d.value as PatchLayerKind); }}>
          <SegmentGroup.Indicator />
          <SegmentGroup.Items items={[{ value: "class", label: "Class" }, { value: "prob", label: "Max p", disabled: p.noProbs },
            { value: "blend", label: "Class × p", disabled: p.noProbs }]} />
        </SegmentGroup.Root>
      </Field>
      {p.layer === "blend" && (
        <>
          <Field label="Confidence as">
            <SegmentGroup.Root size="xs" value={p.blend} data-testid="patch-blend"
              onValueChange={(d) => { if (d.value) p.onBlend(d.value as BlendStyle); }}>
              <SegmentGroup.Indicator />
              <SegmentGroup.Items items={[{ value: "suppress", label: "Fade to grey" }, { value: "shade", label: "Shade (hillshade-like)" }]} />
            </SegmentGroup.Root>
          </Field>
        </>
      )}
      <Checkbox.Root size="sm" checked={p.changeOnly} onCheckedChange={(d) => p.onChangeOnly(!!d.checked)}>
        <Checkbox.HiddenInput data-testid="patch-changeonly" />
        <Checkbox.Control />
        <Checkbox.Label>Change only (from ≠ to)</Checkbox.Label>
      </Checkbox.Root>
      <Checkbox.Root size="sm" checked={p.stableOnly} onCheckedChange={(d) => p.onStableOnly(!!d.checked)}>
        <Checkbox.HiddenInput data-testid="patch-stableonly" />
        <Checkbox.Control />
        <Checkbox.Label>Stable only (from = to)</Checkbox.Label>
      </Checkbox.Root>
      <Checkbox.Root size="sm" disabled={p.noProbs} checked={p.lowConf !== null} onCheckedChange={(d) => p.onLowConf(d.checked ? 0.5 : null)}>
        <Checkbox.HiddenInput data-testid="patch-lowconf" />
        <Checkbox.Control />
        <Checkbox.Label>Low confidence only (max p &lt; t){p.noProbs ? " — no probability files beside these maps" : ""}</Checkbox.Label>
      </Checkbox.Root>
      {p.lowConf !== null && (
        <Field label={<span className="cp-lab" style={{ width: "100%" }}><span className="name">Show only where max p &lt; t</span><output className="val">{p.lowConf.toFixed(2)}</output></span>}>
          <input type="range" min={12} max={100} value={Math.round(p.lowConf * 100)} data-testid="patch-lowconf-t"
            onChange={(e) => p.onLowConf(Number(e.target.value) / 100)} style={{ width: "100%" }} />
        </Field>
      )}
      <Legend {...p} />
    </Stack>
  );
}

/** The one legend for everything drawn (patch and country maps): class swatches, the probability ramp, or one
 *  confidence bar per class -- whichever the Layer choice draws. */
function Legend(p: PatchPickerProps) {
  // each map's ramp starts at its own floor 1/K; with one K (the usual case) the legend can say where
  const ks = [...new Set(p.probClasses.length ? p.probClasses : [Math.round(1 / PROB_MIN)])].sort((a, b) => b - a);
  const floor = ks.length === 1 ? (1 / ks[0]!).toFixed(2) : "1/K";
  const floorNote = ks.length === 1 ? `1/${ks[0]} is the floor` : `the floor is 1/K: ${ks.map((k) => `1/${k}`).join(" or ")}`;
  if (p.layer === "prob" && !p.noProbs) return (
    <chakra.div data-testid="patch-prob-legend" fontSize="2xs" pt="1" borderTopWidth="1px" borderColor="var(--line)">
      <chakra.div h="10px" borderRadius="2px" borderWidth="1px" borderColor="var(--line-strong)" style={{ background: probGradient() }} />
      <chakra.div display="flex" justifyContent="space-between"><span data-testid="prob-legend-min">{floor}</span><span>max<sub>k</sub> p<sub>k</sub> ({floorNote})</span><span data-testid="prob-legend-max">1.00</span></chakra.div>
    </chakra.div>
  );
  if (p.layer === "blend" && !p.noProbs) return (
    <chakra.div data-testid="patch-blend-legend" fontSize="2xs" pt="1" borderTopWidth="1px" borderColor="var(--line)">
      {/* one bar per class, low confidence on the left */}
      {p.classOptions.map((o) => (
        <chakra.div key={o.label} display="flex" alignItems="center" gap="1" mb="1px">
          <chakra.div flex="1" h="8px" borderRadius="2px" style={{ background: blendGradient(o.rgb, p.blend) }} />
          <chakra.span width="56%" whiteSpace="nowrap" overflow="hidden" textOverflow="ellipsis">{o.label}</chakra.span>
        </chakra.div>
      ))}
      <chakra.div display="flex" justifyContent="space-between" width="44%"><span>max p {floor}</span><span>1.00</span></chakra.div>
    </chakra.div>
  );
  return (
    <chakra.div display="flex" flexWrap="wrap" columnGap="3" rowGap="0.5" fontSize="2xs" data-testid="patch-legend"
      pt="1" borderTopWidth="1px" borderColor="var(--line)">
      {p.classOptions.map((o) => (
        <chakra.span key={o.label} display="inline-flex" alignItems="center" gap="1">
          <chakra.i display="inline-block" w="8px" h="8px" borderRadius="2px" style={{ background: `rgb(${o.rgb.join(",")})` }} />{o.label}
        </chakra.span>
      ))}
    </chakra.div>
  );
}

/** The country maps opened from folders: on/off, which product, which maps (when several are open), opacity, and
 *  the class at the selected cell. The map side is imagery.ts (`setMosaicView`, `onMosaicMeta`). */
function CountryMaps(p: PatchPickerProps & { m: MosaicMeta }) {
  const { m } = p;
  const label = (pr: string) => ({ "9class": "9 classes", "4class": "4 classes", "9class_unsharpened": "9 classes, unsharpened",
    "4class_unsharpened": "4 classes, unsharpened", change_gate: "change gate" } as Record<string, string>)[pr] ?? pr.replace(/_/g, " ");
  return (
    <Stack gap="1.5" data-testid="country-maps" borderWidth="1px" borderColor="var(--line-strong)" borderRadius="6px" p="2">
      <Checkbox.Root size="sm" checked={m.on} onCheckedChange={(d) => p.onMosaicView({ on: !!d.checked })}>
        <Checkbox.HiddenInput data-testid="country-on" />
        <Checkbox.Control />
        <Checkbox.Label fontWeight="600">Country map{m.names.length > 1 ? "s" : ""}{m.names.length === 1 ? <chakra.span fontWeight="400" color="var(--muted)"> ({m.names[0]})</chakra.span> : null}</Checkbox.Label>
      </Checkbox.Root>
      {m.on && (
        <>
          {m.names.length > 1 && (
            <chakra.div display="flex" flexWrap="wrap" columnGap="3" data-testid="country-names">
              {m.names.map((n) => (
                <Checkbox.Root key={n} size="sm" checked={m.shown.includes(n) && !m.missing.includes(n)} disabled={m.missing.includes(n)}
                  onCheckedChange={(d) => p.onMosaicView({ show: [n, !!d.checked] })}>
                  <Checkbox.HiddenInput data-testid={`country-show-${n}`} />
                  <Checkbox.Control />
                  <Checkbox.Label title={m.missing.includes(n) ? `no ${label(m.product)} map in this folder` : undefined}>{n}</Checkbox.Label>
                </Checkbox.Root>
              ))}
            </chakra.div>
          )}
          <HStack gap="2" alignItems="flex-end">
            <Field label="Product">
              <NativeSelect.Root size="xs" minW="40">
                <NativeSelect.Field data-testid="country-product" value={m.product}
                  onChange={(e) => { p.onMosaicView({ product: e.target.value }); e.target.blur(); }}>
                  {m.products.map((pr) => <option key={pr} value={pr}>{label(pr)}</option>)}
                </NativeSelect.Field>
                <NativeSelect.Indicator />
              </NativeSelect.Root>
            </Field>
            <Field label={<span className="cp-lab" style={{ width: "100%" }}><span className="name">Opacity</span><output className="val">{Math.round(m.opacity * 100)}%</output></span>}>
              <input type="range" min={10} max={100} step={5} value={Math.round(m.opacity * 100)} data-testid="country-opacity"
                onChange={(e) => p.onMosaicView({ opacity: Number(e.target.value) / 100 })} style={{ width: "100%" }} />
            </Field>
          </HStack>
          {m.readout && <Text fontSize="xs" data-testid="country-readout">{m.readout}</Text>}
        </>
      )}
    </Stack>
  );
}

/** Opening map folders on the project drive (patchmap/folders.ts): the quick selections, a free choice, and a drop
 *  target. Nothing is sent anywhere: the files are read where they are, in the browser. */
function FolderChooser({ onPickFolder, any }: { onPickFolder: (files: File[]) => void; any: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [note, setNote] = useState<{ text: string; err?: boolean } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  /** The map folders of the connected data/inference (Chromium); null until the drive is connected. */
  const [folders, setFolders] = useState<string[] | null>(null);
  const [other, setOther] = useState("");
  /** the browser remembers data/inference but needs one click to view it again (after a restart) */
  const [asleep, setAsleep] = useState(false);
  const viewApi = canViewFolders();
  const refresh = async (root: Awaited<ReturnType<typeof connectedRoot>>) => setFolders(root ? await listMapFolders(root) : null);
  // a drive connected on an earlier visit, still readable without asking (Chrome may keep the grant across visits)
  useEffect(() => {
    if (!viewApi) return;
    void connectedRoot().then(async (root) => { await refresh(root); if (!root) setAsleep(await rememberedButAsleep()); }).catch(() => undefined);
  }, [viewApi]);
  const deliver = (fs: File[] | null) => { if (fs && fs.length) onPickFolder(fs); };
  /** a Firefox pick or a drop: the browser does not say where the folder is, so its name has to be an inference one */
  const deliverNamed = (fs: File[]) => {
    if (!fs.length) return;
    const why = refuseOutsideInference(fs, relativePath);
    if (why) { setNote({ text: why, err: true }); return; }
    setNote(null); onPickFolder(fs);
  };
  const run = async (what: string, f: () => Promise<File[] | null>) => {
    setBusy(what); setNote(null);
    try { deliver(await f()); } catch (e) { setNote({ text: (e as Error).message, err: true }); } finally { setBusy(null); }
  };
  const connect = () => run("connect", async () => {
    // remembered from an earlier visit: allowing it again is one click, no dialog
    if (!folders && asleep) {
      const root = await connectedRoot(true);
      if (root) { setAsleep(false); await refresh(root); return null; }
    }
    // the Linux (GTK) dialog opens in the home folder and has no shortcut to the share: hand it the path
    if (!folders && !/^win/i.test(navigator.platform)) {
      try { await navigator.clipboard.writeText(inferencePath()); setNote({ text: `Path copied: in the dialog press Ctrl+L, paste it (Ctrl+V) and press Enter, then Select. ${inferencePath()}` }); }
      catch { setNote({ text: `In the dialog, go to ${inferencePath()} (Ctrl+L types a path).` }); }
    }
    const c = await connectDrive();
    if (c) { await refresh(c.root); if (c.root) { setAsleep(false); setNote(null); } }
    return c?.files ?? null;
  });
  const openNamed = (folder: string) => run(folder, async () => {
    const fs = await openFolder(folder);
    if (fs !== null) {
      if (!folders) await refresh(await connectedRoot());
      if (!fs.length) setNote({ text: `${folder} has no files in it.` });
      return fs;
    }
    // no folder API (Firefox): copy the path for the dialog's address bar, then open the dialog
    const path = folderPath(folder);
    try { await navigator.clipboard.writeText(path); setNote({ text: `Path copied: paste it into the dialog's address bar (Ctrl+V, Enter), then choose the folder. ${path}` }); }
    catch { setNote({ text: `In the dialog, go to ${path}` }); }
    input.current?.click();
    return null;
  });
  const open = () => run("open", async () => {
    if (viewApi) return viewFolder();
    input.current?.click();
    return null;
  });
  const quickSet = new Set(QUICK_FOLDERS.map((q) => q.folder.toLowerCase()));
  const rest = (folders ?? []).filter((f) => !quickSet.has(f.toLowerCase()));
  // the quick selects, the other folders and the dialog: folded away once a map is open
  const choosers = (
    <>
      <Text fontSize="xs" fontWeight="600">Quick select</Text>
        <Stack gap="1" data-testid="quick-folders">
          {QUICK_FOLDERS.filter((q) => !q.missing).map((q) => {
            const absent = folders !== null && !folders.some((f) => f.toLowerCase() === q.folder.toLowerCase());
            if (absent) return null;
            return (
              <Button key={q.folder} size="xs" variant="outline" justifyContent="flex-start" disabled={absent || busy !== null}
                title={folderPath(q.folder)} data-folder={q.folder} onClick={() => void openNamed(q.folder)}>
                {busy === q.folder ? "Opening… " : ""}{q.label}<chakra.span color="var(--muted)" fontWeight="400" ml="1" overflow="hidden" textOverflow="ellipsis">— {q.note}</chakra.span>
              </Button>
            );
          })}
        </Stack>
        {folders !== null && rest.length > 0 && (
          <HStack gap="1" data-testid="other-folders">
            <NativeSelect.Root size="xs" flex="1">
              <NativeSelect.Field value={other} onChange={(e) => setOther(e.target.value)} data-testid="other-folder">
                <option value="">Another map folder in {inferenceName()}…</option>
                {rest.map((f) => <option key={f} value={f}>{f}</option>)}
              </NativeSelect.Field>
              <NativeSelect.Indicator />
            </NativeSelect.Root>
            <Button size="xs" variant="outline" disabled={!other || busy !== null} onClick={() => void openNamed(other)} data-testid="other-open">
              {busy === other && other ? "Opening…" : "Open"}
            </Button>
          </HStack>
        )}
        <Button size="xs" variant="ghost" disabled={busy !== null} onClick={() => void open()}>
          {busy === "open" ? "Opening…" : any ? `Open another folder in ${inferenceName()}…` : `Open a folder in ${inferenceName()}…`}
        </Button>
        <details data-testid="folder-help">
          <chakra.summary fontSize="xs" color="var(--muted)" cursor="pointer">How folder access works</chakra.summary>
          <Text fontSize="xs" color="var(--muted)" mt="1">
            {viewApi
              ? <>Connect once: in the dialog choose the {inferenceName()} folder ({inferencePath()}). The browser remembers it, and after that every map folder opens in one click; after a browser restart it may ask once more ("Allow again"). A folder higher up (even {driveName()}) also works, but the site is then allowed to read everything under it, so choose inference.</>
              : <>Maps live in {inferencePath()}. This browser cannot remember a folder, so each quick select copies its path for the dialog; Chrome or Edge open them in one click (on Linux: google-chrome).</>}
            {" "}Only map folders in {inferenceName()} open. Each one opened adds to what is shown; they can also be dropped here from the file manager. The maps are
            read from the drive by your browser and stay there: nothing is sent to the website.
            {" "}A map folder never changes once written, so what has been read from one is kept in this browser (up to 1.5 GB, oldest dropped first)
            and opens without the drive the next time; a folder that was rewritten is read again.{" "}
            <chakra.button textDecoration="underline" data-testid="clear-file-cache"
              onClick={() => void clearFileCache().then(() => setNote({ text: "Cached maps removed from this browser." }))}>Remove the cached maps</chakra.button>
          </Text>
        </details>
    </>
  );
  return (
    <Stack gap="1" data-testid="patch-folder"
      onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; }}
      onDrop={(e) => { e.preventDefault(); void droppedFiles(e.dataTransfer).then(deliverNamed); }}>
      {/* the Firefox route; webkitdirectory is not in React's input types, so it is set as a plain attribute */}
      <input ref={input} type="file" multiple hidden data-testid="patch-folder-input"
        {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
        onChange={(e) => { const fs = [...(e.target.files ?? [])]; e.target.value = ""; deliverNamed(fs); }} />
      {viewApi && (
        <HStack justifyContent="space-between" data-testid="drive-status">
          <Text fontSize="xs" color={folders ? "var(--ok, #15803d)" : "var(--muted)"}>
            {folders ? `✓ Project drive connected (${folders.length} map folder${folders.length === 1 ? "" : "s"})` : asleep ? "Project drive remembered: allow viewing it again" : "1. Connect the project drive, 2. open a map"}
          </Text>
          <Button size={folders ? "2xs" : "xs"} variant={folders ? "ghost" : "solid"} colorPalette={folders ? undefined : "blue"} disabled={busy !== null} onClick={() => void connect()} data-testid="drive-connect">
            {busy === "connect" ? "Connecting…" : folders ? "change" : asleep ? "Allow again" : /^win/i.test(navigator.platform) ? "Connect the P drive…" : "Connect the project drive…"}
          </Button>
        </HStack>
      )}
      {any ? (
        <details data-testid="open-more">
          <chakra.summary fontSize="xs" fontWeight="600" cursor="pointer">Open more maps</chakra.summary>
          <Stack gap="1" mt="1">{choosers}</Stack>
        </details>
      ) : choosers}
      {note && <Text fontSize="xs" color={note.err ? "var(--err)" : "var(--muted)"} data-testid="folder-note" wordBreak="break-all">{note.text}</Text>}
    </Stack>
  );
}

/** "Label only these classes": pick map classes, and a polygon or box then labels only the cells mapped as one of them
 *  (as the cluster mask does for clusters). The classes come from the loaded patch map and the drawn country maps. */
function ClassMask(p: Pick<PatchPickerProps, "classOptions" | "classPick" | "onClassPick" | "classBusy">) {
  const on = new Set(p.classPick);
  const toggle = (l: string) => p.onClassPick(on.has(l) ? p.classPick.filter((x) => x !== l) : [...p.classPick, l]);
  return (
    <Stack gap="1" data-testid="class-mask">
      <HStack justifyContent="space-between">
        <Text fontSize="xs" fontWeight="600">Label only these classes</Text>
        {p.classPick.length > 0 && <chakra.button fontSize="2xs" color="var(--muted)" textDecoration="underline" onClick={() => p.onClassPick([])}>clear</chakra.button>}
      </HStack>
      <chakra.div display="flex" flexWrap="wrap" gap="1">
        {p.classOptions.map((o) => (
          <chakra.button key={o.label} data-class={o.label} aria-pressed={on.has(o.label)} onClick={() => toggle(o.label)}
            display="inline-flex" alignItems="center" gap="1" px="1.5" py="0.5" borderRadius="4px" fontSize="2xs" borderWidth="1px"
            borderColor={on.has(o.label) ? "var(--accent, #2563eb)" : "var(--line-strong)"} bg={on.has(o.label) ? "var(--accent-soft, rgba(37,99,235,.12))" : "transparent"}
            fontWeight={on.has(o.label) ? "600" : "400"}>
            <chakra.i display="inline-block" w="8px" h="8px" borderRadius="2px" style={{ background: `rgb(${o.rgb.join(",")})` }} />{o.label}
          </chakra.button>
        ))}
      </chakra.div>
      <Text fontSize="xs" color="var(--muted)">
        {p.classBusy ? "Reading the map classes under the shape…" : p.classPick.length
          ? `A polygon, box or paint now labels only its cells mapped as ${p.classPick.join(" or ")}. On a country map the classes are read from the drive, so zoom in: a shape may cover at most 500 km².`
          : "Pick one or more (click a swatch, or shift-click the map class on the map), and a polygon, box or paint then labels only the cells the loaded map shows as those classes: the label you give is stored for those cells only."}
      </Text>
    </Stack>
  );
}
