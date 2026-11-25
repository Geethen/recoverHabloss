// The patch picker: choose one of the W1ac25 nine-class maps found on disk (/maps/index.json, a glob on
// the server) and a seed block, and the map flies to its bounds and draws it. Everything it shows about
// the classes (names, colours) comes from the map's .qml, never from a hard-coded legend.
import { Checkbox, chakra, HStack, NativeSelect, SegmentGroup, Stack, Text } from "@chakra-ui/react";
import { Field } from "../shared/index.js";
import type { IndexEntry, PatchMap } from "../patchmap/load.js";
import type { PatchLayerKind } from "../patchmap/render.js";
import { PROB_MIN, probGradient } from "../patchmap/render.js";

export type PatchPickerProps = {
  index: IndexEntry[] | null;
  /** index load error, if any */
  indexError: string | null;
  entry: IndexEntry | null;
  patch: PatchMap | null;
  status: string;
  opacity: number;
  changeOnly: boolean;
  /** step 3: only the classes whose two ends are equal. Mutually exclusive with `changeOnly`. */
  stableOnly: boolean;
  visible: boolean;
  /** step 3: this patch has no probability map beside it: the probability layer and the low-confidence filter are off */
  noProbs: boolean;
  /** step 3: which layer of the patch is drawn */
  layer: PatchLayerKind;
  onLayer: (l: PatchLayerKind) => void;
  /** step 3: "show only where max p < t" (null = off) */
  lowConf: number | null;
  onLowConf: (t: number | null) => void;
  onPick: (entry: IndexEntry | null) => void;
  onOpacity: (v: number) => void;
  onChangeOnly: (v: boolean) => void;
  onStableOnly: (v: boolean) => void;
  onVisible: (v: boolean) => void;
};

export function PatchPicker(p: PatchPickerProps) {
  const patches = [...new Set((p.index ?? []).map((m) => m.patch))];
  const blocks = (patch: string) => (p.index ?? []).filter((m) => m.patch === patch).map((m) => m.block);
  const cur = p.entry?.patch ?? "";
  const pick = (patch: string, block?: string) => {
    if (!patch) { p.onPick(null); return; }
    const opts = (p.index ?? []).filter((m) => m.patch === patch);
    p.onPick(opts.find((m) => m.block === block) ?? opts[0] ?? null);
  };
  return (
    <Stack gap="2" data-testid="patch-picker" borderBottomWidth="1px" borderColor="gray.200" pb="3">
      <Text fontWeight="semibold">Model map (W1ac25, nine classes)</Text>
      <HStack gap="2" alignItems="flex-end">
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
          <NativeSelect.Root size="sm" width="20" disabled={!cur}>
            <NativeSelect.Field data-testid="block-select" value={p.entry?.block ?? ""}
              onChange={(e) => { pick(cur, e.target.value); e.target.blur(); }}>
              {cur ? blocks(cur).map((b) => <option key={b} value={b}>{b}</option>) : <option value="">-</option>}
            </NativeSelect.Field>
            <NativeSelect.Indicator />
          </NativeSelect.Root>
        </Field>
      </HStack>
      {p.indexError && <Text fontSize="xs" color="red.600">Could not list the maps: {p.indexError}</Text>}
      {p.index && p.index.length === 0 && <Text fontSize="xs" color="gray.600">No W1ac25 nine-class maps found in data/inference.</Text>}
      <Text fontSize="xs" color="gray.600" data-testid="patch-status">{p.status}</Text>
      {p.patch && (
        <>
          <Checkbox.Root size="sm" checked={p.visible} onCheckedChange={(d) => p.onVisible(!!d.checked)}>
            <Checkbox.HiddenInput data-testid="patch-visible" />
            <Checkbox.Control />
            <Checkbox.Label>Show the model map</Checkbox.Label>
          </Checkbox.Root>
          <Field label="Layer">
            <SegmentGroup.Root size="xs" value={p.layer} data-testid="patch-layer"
              onValueChange={(d) => { if (d.value) p.onLayer(d.value as PatchLayerKind); }}>
              <SegmentGroup.Indicator />
              <SegmentGroup.Items items={[{ value: "class", label: "Class map" }, { value: "prob", label: "Max-class probability", disabled: p.noProbs }]} />
            </SegmentGroup.Root>
          </Field>
          {p.layer === "prob" && (
            <chakra.div data-testid="patch-prob-legend" fontSize="2xs">
              <chakra.div h="10px" borderRadius="2px" borderWidth="1px" borderColor="gray.300" style={{ background: probGradient() }} />
              <chakra.div display="flex" justifyContent="space-between"><span data-testid="prob-legend-min">{PROB_MIN.toFixed(2)}</span><span>max<sub>k</sub> p<sub>k</sub> (1/9 is the floor)</span><span data-testid="prob-legend-max">1.00</span></chakra.div>
            </chakra.div>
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
            <Checkbox.Label>Low confidence only (max p &lt; t){p.noProbs ? " — no probability map for this patch" : ""}</Checkbox.Label>
          </Checkbox.Root>
          {p.lowConf !== null && (
            <Field label={`Show only where max p < ${p.lowConf.toFixed(2)}`}>
              <input type="range" min={12} max={100} value={Math.round(p.lowConf * 100)} data-testid="patch-lowconf-t"
                onChange={(e) => p.onLowConf(Number(e.target.value) / 100)} style={{ width: "100%" }} />
            </Field>
          )}
          <Field label={`Opacity: ${Math.round(p.opacity * 100)}%`}>
            <input type="range" min={0} max={100} value={Math.round(p.opacity * 100)} data-testid="patch-opacity"
              onChange={(e) => p.onOpacity(Number(e.target.value) / 100)} style={{ width: "100%" }} />
          </Field>
          <chakra.div display="flex" flexWrap="wrap" gap="1" fontSize="2xs" data-testid="patch-legend">
            {p.patch.legend.names.map((n, code) => p.patch!.legend.has[code] ? (
              <chakra.span key={code} display="inline-flex" alignItems="center" gap="1" mr="2">
                <chakra.i display="inline-block" w="8px" h="8px" borderRadius="2px"
                  style={{ background: `rgb(${p.patch!.legend.colors[code]!.join(",")})` }} />{n}
              </chakra.span>
            ) : null)}
          </chakra.div>
        </>
      )}
    </Stack>
  );
}
