/**
 * Visualizes:
 * 1) 2D Cross-Modal Attention Matrix (Audio Time Slices x Transcript Tokens)
 * 2) Temporal Emotion & Arousal Timeline across audio segments
 */
export default function CrossAttentionHeatmap({ matrixData = {}, timeline = [], t = {} }) {
  const { tokens = [], time_labels = [], matrix = [] } = matrixData;

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* 2D Cross-Attention Matrix */}
      <div className="glass-card rounded-[22px] p-5 lg:col-span-7">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900">{t.crossMapTitle || "2D Cross-Modal Attention Map"}</h3>
            <p className="text-[11px] text-slate-500">
              {t.crossMapSub || "MultiheadAttention alignment between Audio Frames (rows) and Transcript Words (cols)"}
            </p>
          </div>
          <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[10px] font-semibold text-sky-800">
            Audio → Text
          </span>
        </div>

        {tokens.length === 0 || matrix.length === 0 ? (
          <div className="rounded-2xl bg-white/60 p-6 text-center text-xs text-slate-500">
            Provide both Audio + Transcript to visualize the 2D Cross-Attention alignment matrix.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-1 text-center text-[10px]">
              <thead>
                <tr>
                  <th className="p-1 text-left font-semibold text-slate-400">Frame</th>
                  {tokens.slice(0, 12).map((tok, i) => (
                    <th key={`${tok}-${i}`} className="max-w-[64px] truncate px-1 py-1 font-semibold text-slate-700">
                      {tok}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.map((row, rIdx) => (
                  <tr key={rIdx}>
                    <td className="pr-2 text-left font-semibold text-slate-500">
                      {time_labels[rIdx] || `T${rIdx + 1}`}
                    </td>
                    {row.slice(0, 12).map((val, cIdx) => (
                      <td
                        key={cIdx}
                        title={`${time_labels[rIdx]} ↔ "${tokens[cIdx]}": ${Math.round(val * 100)}%`}
                        style={{
                          backgroundColor: `rgba(14, 165, 233, ${0.08 + val * 0.82})`,
                        }}
                        className={`h-5 rounded-md font-medium ${
                          val > 0.6 ? "text-white" : "text-slate-700"
                        }`}
                      >
                        {Math.round(val * 100)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Temporal Emotion Shift Timeline */}
      <div className="glass-card rounded-[22px] p-5 lg:col-span-5">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900">{t.timelineTitle || "Temporal Emotion Timeline"}</h3>
            <p className="text-[11px] text-slate-500">{t.timelineSub || "Sliding-window acoustic emotion & arousal shift"}</p>
          </div>
          <span className="rounded-full bg-cyan-100 px-2.5 py-0.5 text-[10px] font-semibold text-cyan-800">
            {timeline.length} segments
          </span>
        </div>

        {timeline.length === 0 ? (
          <div className="rounded-2xl bg-white/60 p-6 text-center text-xs text-slate-500">
            Audio signal required for sliding-window temporal timeline.
          </div>
        ) : (
          <div className="space-y-2.5">
            {timeline.map((step, idx) => (
              <div
                key={idx}
                className="flex items-center gap-3 rounded-2xl bg-white/70 px-3 py-2 text-xs"
              >
                <span className="w-11 shrink-0 font-mono text-[11px] font-semibold text-slate-500">
                  {step.time_sec.toFixed(1)}s
                </span>
                <span className="w-16 shrink-0 rounded-full bg-sky-100 px-2 py-0.5 text-center text-[11px] font-semibold capitalize text-sky-800">
                  {step.emotion}
                </span>
                <div className="flex-1">
                  <div className="h-2 overflow-hidden rounded-full bg-slate-200">
                    <div
                      style={{ width: `${Math.round(step.confidence * 100)}%` }}
                      className="h-full rounded-full bg-gradient-to-r from-sky-500 to-cyan-400"
                    />
                  </div>
                </div>
                <span className="w-10 text-right font-bold text-slate-800">
                  {Math.round(step.confidence * 100)}%
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
