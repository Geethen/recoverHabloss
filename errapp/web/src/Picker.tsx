// The label picker: the true nine-class transition of the cells just marked. Keys 1-9 (legend code order + 1) while it
// is open; Enter takes the highlighted one (the last used); Esc goes back to the draft. The key handling lives in
// useMarking.onKey; this is only the picture.
export function Picker(p: {
  names: string[]; colors: Record<string, number[]>; suggested: string; n: number;
  onChoose: (name: string) => void; onCancel: () => void;
}) {
  return (
    <div className="picker" data-testid="picker" onMouseDown={(e) => e.stopPropagation()}>
      <div className="picker-h">True transition of these {p.n} cells <span style={{ color: "var(--dim)" }}>· Enter = highlighted · Esc back</span></div>
      {p.names.map((n, k) => {
        const c = p.colors[n] ?? [136, 136, 136];
        return (
          <div key={n} data-label={n} className={`pk ${n === p.suggested ? "sug" : ""}`} onClick={() => p.onChoose(n)}>
            <kbd>{k + 1}</kbd><span className="sw" style={{ background: `rgb(${c[0]},${c[1]},${c[2]})` }} />{n}
          </div>
        );
      })}
    </div>
  );
}
