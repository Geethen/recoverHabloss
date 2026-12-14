// The patch strip at the bottom of the map: one dot per H_p13a05 patch. PORTED from the deployed app's sample
// strip (the dots of a batch):
//   markup      app/label_app.html 502            <div id="strip" role="toolbar" ...>
//   paintDot    app/js/app.js 2330-2349           class / title / aria-label / roving tabindex / aria-current / number
//   buildStrip  app/js/app.js 2351-2370           one `.dot[role=button][data-i]` per item
//   scrollStripToCurrent  2385-2388               the current dot scrolled into view
//   wireStrip   app/js/app.js 2391-2411           delegated click, and the focused strip's own keys
//   CSS         app/app.css 751-771 (+ 698)       in label.css
// What the dot MEANS here: each dot is a patch (not a batch point); `cur` = the loaded patch; `done` = the
// patch has at least one saved label inside its bounding box. The app's other states (skipped, deferred,
// other) mean things about a point's queue and have no counterpart here, so they are not drawn.
import { useEffect, useRef } from "react";
import { markKeyboardFocus } from "../label/keys.js";

export type StripPatch = {
  /** patch name (the tooltip) */
  name: string;
  /** saved labels inside its bounding box */
  labels: number;
  /** marked as looked over by this expert (Y), labelled or not */
  checked?: boolean;
};

export function PatchStrip({ patches, current, onGo }: { patches: StripPatch[]; current: number; onGo: (i: number) => void }) {
  const ref = useRef<HTMLDivElement>(null);
  // scrollStripToCurrent (app.js 2385-2388)
  useEffect(() => {
    const el = ref.current?.children[current] as HTMLElement | undefined;
    el?.scrollIntoView?.({ block: "nearest", inline: "center" });
  }, [current, patches.length]);

  // wireStrip's keydown (app.js 2391-2411): ←/→/Home/End/Enter/Space walk the strip and keep the FOCUS with it,
  // which the window handler's ←/→ would not.
  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const dot = (e.target as HTMLElement).closest?.(".dot") as HTMLElement | null;
    if (!dot) return;
    // a modified key is not the strip's: Shift+arrows step saved labels, Alt+arrows are the browser's (the app's handler has no modifiers either)
    if (e.shiftKey || e.ctrlKey || e.altKey || e.metaKey) return;
    const i = Number(dot.dataset.i);
    let to: number | null = null;
    if (e.key === "ArrowRight") to = Math.min(patches.length - 1, i + 1);
    else if (e.key === "ArrowLeft") to = Math.max(0, i - 1);
    else if (e.key === "Home") to = 0;
    else if (e.key === "End") to = patches.length - 1;
    else if (e.key === "Enter" || e.key === " ") to = i;
    else return;
    e.preventDefault();
    e.stopPropagation();
    onGo(to);
    const next = ref.current?.children[to] as HTMLElement | undefined;
    if (next) { markKeyboardFocus(); next.focus(); }
  };

  return (
    <div id="strip" ref={ref} role="toolbar" aria-label="Patches (H_p13a05 maps)" data-testid="strip"
      onClick={(e) => { const dot = (e.target as HTMLElement).closest(".dot") as HTMLElement | null; if (dot) onGo(Number(dot.dataset.i)); }}
      onKeyDown={onKeyDown}>
      {patches.map((p, i) => {
        const cur = i === current;
        // roving tabindex: the current dot is the one Tab stop; with no patch loaded yet, the first dot is (else Tab skips the strip)
        const tab = cur || (current < 0 && i === 0);
        const done = p.labels > 0;
        // paintDot (app.js 2330-2349)
        const title = p.name + (done ? ` — ${p.labels} saved label${p.labels === 1 ? "" : "s"}` : " — no saved labels")
          + (p.checked ? " — checked" : "");
        return (
          <div key={p.name} className={"dot" + (done ? " done" : "") + (p.checked ? " checked" : "") + (cur ? " cur" : "")} role="button" data-i={i}
            title={title} aria-label={title} tabIndex={tab ? 0 : -1} aria-current={cur ? "true" : "false"}
            data-testid={`strip-dot-${p.name}`}>{p.checked ? "✓" : done ? "" : String(i + 1)}</div>
        );
      })}
    </div>
  );
}
