/**
 * 3-Segment Tri-Modal Cognitive Gate Donut Ring (Audio + Text + Face Vision).
 */
export default function DonutChart({ audioPct = 34, textPct = 33, facePct = 33 }) {
  const radius = 56;
  const stroke = 13;
  const norm = radius - stroke / 2;
  const circ = 2 * Math.PI * norm;

  const total = Math.max(audioPct + textPct + facePct, 1);
  const aFrac = audioPct / total;
  const tFrac = textPct / total;
  const fFrac = facePct / total;

  const aLen = aFrac * circ;
  const tLen = tFrac * circ;
  const fLen = fFrac * circ;

  const dominantPct = Math.round(Math.max(audioPct, textPct, facePct));
  const dominantName =
    audioPct >= textPct && audioPct >= facePct
      ? "Audio"
      : textPct >= facePct
      ? "Text"
      : "Face";

  return (
    <div className="flex flex-col items-center gap-2">
      <div className="relative flex items-center justify-center">
        <svg width="142" height="142" className="-rotate-90">
          <circle cx="71" cy="71" r={norm} fill="transparent" stroke="rgba(148,163,184,0.22)" strokeWidth={stroke} />
          {aLen > 0.5 && (
            <circle
              cx="71"
              cy="71"
              r={norm}
              fill="transparent"
              stroke="#0ea5e9"
              strokeWidth={stroke}
              strokeDasharray={`${aLen} ${circ}`}
              strokeDashoffset={0}
            />
          )}
          {tLen > 0.5 && (
            <circle
              cx="71"
              cy="71"
              r={norm}
              fill="transparent"
              stroke="#6366f1"
              strokeWidth={stroke}
              strokeDasharray={`${tLen} ${circ}`}
              strokeDashoffset={-aLen}
            />
          )}
          {fLen > 0.5 && (
            <circle
              cx="71"
              cy="71"
              r={norm}
              fill="transparent"
              stroke="#10b981"
              strokeWidth={stroke}
              strokeDasharray={`${fLen} ${circ}`}
              strokeDashoffset={-(aLen + tLen)}
            />
          )}
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="text-xl font-bold tracking-tight text-slate-900">{dominantPct}%</span>
          <span className="text-[10px] font-semibold text-slate-500">{dominantName} Lead</span>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-3 text-[10px] font-semibold text-slate-700">
        <span className="inline-flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-[#0ea5e9]" /> Audio {Math.round(audioPct)}%
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-[#6366f1]" /> Text {Math.round(textPct)}%
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-[#10b981]" /> Face {Math.round(facePct)}%
        </span>
      </div>
    </div>
  );
}
