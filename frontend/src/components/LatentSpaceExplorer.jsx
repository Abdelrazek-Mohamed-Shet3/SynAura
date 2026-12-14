/**
 * Interactive 2D PCA Latent Embedding Space Explorer.
 * Displays 270 held-out test embeddings clustered by emotion + the live projected point.
 */
const EMOTION_COLORS = {
  neutral: "#38bdf8",
  happy: "#10b981",
  sad: "#6366f1",
  angry: "#ef4444",
  fear: "#f59e0b",
  surprise: "#06b6d4",
};

export default function LatentSpaceExplorer({ latentMap = {}, livePoint = null, liveEmotion = "neutral", title, subtitle }) {
  const points = latentMap.points || [];
  const variance = latentMap.explained_variance_ratio || [];

  const allX = points.map((p) => p.x).concat(livePoint ? [livePoint.x] : []);
  const allY = points.map((p) => p.y).concat(livePoint ? [livePoint.y] : []);
  const minX = allX.length ? Math.min(...allX) - 0.8 : -5;
  const maxX = allX.length ? Math.max(...allX) + 0.8 : 5;
  const minY = allY.length ? Math.min(...allY) - 0.8 : -5;
  const maxY = allY.length ? Math.max(...allY) + 0.8 : 5;

  const w = 360;
  const h = 210;
  const pad = 16;

  const mapX = (x) => pad + ((x - minX) / Math.max(maxX - minX, 1e-6)) * (w - pad * 2);
  const mapY = (y) => h - pad - ((y - minY) / Math.max(maxY - minY, 1e-6)) * (h - pad * 2);

  return (
    <div className="glass-card rounded-[22px] p-5">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-slate-900">{title || "2D Neural Latent Space (PCA)"}</h3>
          <p className="text-[11px] text-slate-500">
            {subtitle || "Held-out test clusters + live utterance projection"}
          </p>
        </div>
        {variance.length === 2 && (
          <span className="rounded-full bg-white/85 px-2.5 py-0.5 text-[10px] font-semibold text-slate-600">
            PC1+PC2: {Math.round((variance[0] + variance[1]) * 100)}% var
          </span>
        )}
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="h-[195px] w-full rounded-2xl bg-white/65">
        {/* Reference crosshair */}
        <line x1={pad} y1={h / 2} x2={w - pad} y2={h / 2} stroke="rgba(148,163,184,0.28)" strokeDasharray="3 3" />
        <line x1={w / 2} y1={pad} x2={w / 2} y2={h - pad} stroke="rgba(148,163,184,0.28)" strokeDasharray="3 3" />

        {points.map((pt, idx) => (
          <circle
            key={idx}
            cx={mapX(pt.x)}
            cy={mapY(pt.y)}
            r="3.2"
            fill={EMOTION_COLORS[pt.emotion] || "#94a3b8"}
            fillOpacity="0.62"
          />
        ))}

        {livePoint && (
          <g>
            <circle
              cx={mapX(livePoint.x)}
              cy={mapY(livePoint.y)}
              r="11"
              fill={EMOTION_COLORS[liveEmotion] || "#0ea5e9"}
              fillOpacity="0.24"
            />
            <circle
              cx={mapX(livePoint.x)}
              cy={mapY(livePoint.y)}
              r="5.5"
              fill="#0b131d"
              stroke="#ffffff"
              strokeWidth="2"
            />
            <text
              x={mapX(livePoint.x)}
              y={Math.max(14, mapY(livePoint.y) - 10)}
              textAnchor="middle"
              className="fill-slate-900 text-[9.5px] font-bold uppercase"
            >
              LIVE ({liveEmotion})
            </text>
          </g>
        )}
      </svg>

      <div className="mt-2.5 flex flex-wrap items-center justify-center gap-3 text-[10px] font-semibold text-slate-700">
        {Object.entries(EMOTION_COLORS).map(([emo, col]) => (
          <span key={emo} className="inline-flex items-center gap-1 capitalize">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: col }} />
            {emo}
          </span>
        ))}
      </div>
    </div>
  );
}
