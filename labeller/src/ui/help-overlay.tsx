import { Box, Heading, Text } from "@chakra-ui/react";
import { CLASSES, FLAGS } from "../label/classes.js";

const ROWS: [string, string][] = [
  ...CLASSES.map((c): [string, string] => [`${c.k} / ${c.k2}`, `${c.key}: ${c.k} sets the 2018 class, ${c.k2} the 2024 class`]),
  ...FLAGS.map((f): [string, string] => [f.k, `${f.label}: ${f.tip}`]),
  ["1 / 2 / 3", "confidence (required to save, except for cannot interpret)"],
  ["Enter", "save the selected cell"],
  ["Ctrl+Enter", "save from inside the notes box"],
  ["← / →", "previous / next patch of the strip at the bottom (loads it like the picker does; clamped at the ends)"],
  ["Shift+← / Shift+→", "previous / next saved label (flies to the cell or polygon and selects it)"],
  ["Home / End / Enter / Space", "on a focused dot of the strip: first / last patch, or load this one (Tab reaches the strip)"],
  ["Backspace", "back to the cell you were on before (while drawing a polygon: drop the last vertex)"],
  ["V / B", "show the 2018 / 2024 imagery of the active source: a single Wayback release, Sentinel-2 cloudless, or the Dynamic World / ESRI pair"],
  ["O", "the point-sample tool: every click labels the 10 m cell under it (inside a saved polygon too, and without feeding Similarity / Classifier), and it stays on after a save, so click, label, Enter, click. Saved points get a dot at every zoom. O or Esc goes back to the hand"],
  ["Y", "mark the loaded patch as checked (looked over), with or without labels: a patch where the map is right needs no polygon, and this says it was looked at. Y again clears it. The strip shows ✓; 'Checked CSV' under the strip exports the list"],
  ["P", "draw a polygon: click vertices; Enter or double-click closes, Backspace drops the last vertex, Esc cancels. The polygon is then labelled like a cell"],
  ["Delete", "delete the selected saved label (asks first)"],
  ["Alt+click", "select the 10 m cell under a saved polygon instead of the polygon"],
  ["Space", "hide every layer but the imagery (embeddings, model map, Earth Engine overlays, outlines). The saved labels stay: only L (the eye) hides them. The basemap and whatever V / B shows (Wayback and its swipe, Sentinel-2 cloudless, a Dynamic World / ESRI year) stay; only V / B change them; press again to restore exactly what was shown. Hold it for a moment instead to peek: the layers return on release"],
  ["L", "hide the labels only (saved cells, point dots, polygons and their masks, the brush strokes not yet labelled and the selection's cell mask); the embeddings, model map, imagery and the selection's outline stay. L again, or click the pill, shows them"],
  ["Esc", "return to the hand tool (toolbar at the top right of the map: hand, polygon, box), cancelling an unfinished polygon or box; else close this help / blur the focused control"],
  ["Box tool", "the third toolbar button: a rectangle centred on the screen. Drag its edges or corners to size it, its inside to move it; Enter labels every 10 m cell in it as one label -- in Classifier, Clusters or Change mode only the cells the classifier shows, the picked clusters hold, or the change overlay shows (1 − cos ≥ the threshold) (the box is then only scanned, up to 5,000,000 cells)"],
  ["Paint tool", "the brush on the toolbar: hold the left button to paint 10 m cells, the right to erase them, the middle to pan (the wheel zooms). Ctrl+= / Ctrl+- make the brush larger / smaller, Backspace undoes a stroke. Enter (Label these cells) makes the painted cells one label (only those of the picked map classes, when classes are picked under Label only these classes); the tool stays on for the next. Esc ends it"],
  ["While a shape is open", "the label panel waits: a box, a polygon or paint not yet turned into a selection has no classes to take, so the class, flag and confidence buttons (and their keys) unlock after Label these cells / closing the polygon"],
  ["?", "this help"],
  ["Click", "select the 10 m cell AND do what the mode does (query, classifier example)"],
  ["Shift+click", "classifier mode: a negative example (the example's only modifier binding, unchanged). Clusters mode: add or remove the cluster under the pointer from the clusters that count towards labels"],
];

export function HelpOverlay({ onClose }: { onClose: () => void }) {
  return (
    <Box
      data-testid="help-overlay"
      position="absolute" inset="0" zIndex={3000} bg="blackAlpha.600"
      display="flex" alignItems="center" justifyContent="center"
      onClick={onClose}
    >
      <Box bg="var(--surface)" color="var(--ink)" borderRadius="lg" p="5" maxW="720px" maxH="85%" overflowY="auto"
        onClick={(e) => e.stopPropagation()}>
        <Heading size="md" mb="3">Keyboard shortcuts</Heading>
        <Text fontSize="xs" color="var(--muted)" mb="3">
          Keys are ignored while typing in a text box, a text area or a select. The labelling keys are
          the deployed labelling app's.
        </Text>
        <Box as="table" fontSize="sm" width="100%">
          <tbody>
            {ROWS.map(([k, d]) => (
              <tr key={k}>
                <Box as="td" pr="3" py="0.5" whiteSpace="nowrap" fontFamily="mono" fontWeight="bold" verticalAlign="top">{k}</Box>
                <Box as="td" py="0.5">{d}</Box>
              </tr>
            ))}
          </tbody>
        </Box>
        <Text fontSize="xs" color="var(--muted)" mt="3">Esc or click outside to close.</Text>
      </Box>
    </Box>
  );
}
