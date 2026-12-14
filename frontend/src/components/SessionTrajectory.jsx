/**
 * Multi-turn Session Cognitive Trajectory:
 * Tracks valence & arousal evolution across sequential utterances in the live session.
 */
export default function SessionTrajectory({ turns = [], title, subtitle, onClear }) {
  const w = 360;
  const h = 150;
  const pad = 20;

  let trendLabel = "Baseline";
  let trendClass = "bg-sky-100 text-sky-800";
  if (turns.length >= 2) {
    const first = turns[0];
    const last = turns[turns.length - 1];
    const dv = last.valence - first.valence;
    const da = last.arousal - first.arousal;
    if (dv <= -0.35 && da >= 0.15) {
      trendLabel = "Escalating Stress";
      trendClass = "bg-rose-100 text-rose-700";
    } else if (dv >= 0.35) {
      trendLabel = "Positive Recovery";
      trendClass = "bg-emerald-100 text-emerald-700";
    } else if (Math.abs(dv) >= 0.4) {
      trendLabel = "Emotional Shift";
      trendClass = "bg-amber-100 text-amber-800";
    } else {
      trendLabel = "Steady Affect";
    }
  }

  const valencePts = turns
    .map((t, i) => {
      const x = pad + (i / Math.max(1, turns.length - 1)) * (w - pad * 2);
      const y = h / 2 - (t.valence * (h / 2 - pad));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const arousalPts = turns
    .map((t, i) => {
      const x = pad + (i / Math.max(1, turns.length - 1)) * (w - pad * 2);
      const y = h - pad - t.arousal * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="glass-card rounded-[22px] p-5">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-slate-900">{title || "Session Cognitive Trajectory"}</h3>
          <p className="text-[11px] text-slate-500">
            {subtitle || "Multi-turn valence & arousal shifts across this session"}
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          <span className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold ${trendClass}`}>
            {trendLabel}
          </span>
          {turns.length > 0 && onClear && (
            <button
              onClick={onClear}
              className="rounded-full bg-white/80 px-2 py-0.5 text-[10px] font-semibold text-slate-600 hover:bg-white"
            >
              Reset
            </button>
          )}
        </div>
      </div>

      {turns.length === 0 ? (
        <div className="rounded-2xl bg-white/60 p-6 text-center text-xs text-slate-500">
          Run 2+ utterances in Live Studio to track session cognitive trajectory.
        </div>
      ) : (
        <>
          <svg viewBox={`0 0 ${w} ${h}`} className="h-[150px] w-full rounded-2xl bg-white/65">
            <line x1={pad} y1={h / 2} x2={w - pad} y2={h / 2} stroke="rgba(148,163,184,0.4)" strokeDasharray="3 3" />
            {turns.length > 1 && (
              <>
                <polyline fill="none" stroke="#0ea5e9" strokeWidth="2.4" strokeLinecap="round" points={valencePts} />
                <polyline fill="none" stroke="#f59e0b" strokeWidth="2" strokeDasharray="4 2" points={arousalPts} />
              </>
            )}
            {turns.map((t, i) => {
              const x = pad + (i / Math.max(1, turns.length - 1)) * (w - pad * 2);
              const vy = h / 2 - t.valence * (h / 2 - pad);
              return (
                <g key={i}>
                  <circle cx={x} cy={vy} r="4" fill="#0284c7" stroke="#ffffff" strokeWidth="1.5" />
                  <text x={x} y={h - 5} textAnchor="middle" className="fill-slate-500 text-[8.5px] font-semibold">
                    T{i + 1}:{t.emotion.slice(0, 3)}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="mt-2 flex items-center justify-center gap-4 text-[10px] font-semibold text-slate-600">
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-4 rounded bg-[#0ea5e9]" /> Valence (-1..+1)
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-0.5 w-4 border-t-2 border-dashed border-[#f59e0b]" /> Arousal (0..1)
            </span>
          </div>
        </>
      )}
    </div>
  );
}
