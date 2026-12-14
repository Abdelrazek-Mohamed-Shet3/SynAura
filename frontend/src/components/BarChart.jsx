/**
 * Crisp sky-blue rounded bar chart matching the "Commission by month" reference panel.
 */
export default function BarChart({ probabilities = {}, predictedEmotion = "" }) {
  const entries = Object.entries(probabilities);
  const maxVal = Math.max(...entries.map(([, v]) => v), 0.1);

  return (
    <div className="flex h-[215px] flex-col justify-between pt-2">
      <div className="relative flex flex-1 items-end gap-3 border-b border-slate-300/60 pb-2 pt-6">
        {/* Horizontal dashed reference lines */}
        <div className="pointer-events-none absolute inset-x-0 top-6 flex flex-col justify-between h-[calc(100%-30px)] opacity-40">
          <div className="border-t border-dashed border-slate-400" />
          <div className="border-t border-dashed border-slate-400" />
          <div className="border-t border-dashed border-slate-400" />
        </div>

        {entries.map(([emotion, prob]) => {
          const pct = Math.round(prob * 100);
          const heightPct = Math.max(8, (prob / Math.max(maxVal, 0.35)) * 100);
          const isWinner = emotion === predictedEmotion;
          return (
            <div key={emotion} className="group relative flex flex-1 flex-col items-center h-full justify-end">
              <span
                className={`mb-1.5 rounded-md px-1.5 py-0.5 text-[11px] font-semibold transition ${
                  isWinner
                    ? "bg-slate-900 text-white shadow-sm"
                    : "text-slate-600 opacity-85 group-hover:opacity-100"
                }`}
              >
                {pct}%
              </span>
              <div
                style={{ height: `${heightPct}%` }}
                className={`w-full max-w-[46px] rounded-t-xl transition-all duration-500 ${
                  isWinner
                    ? "bg-gradient-to-t from-[#0284c7] to-[#22d3ee] shadow-[0_6px_18px_rgba(14,165,233,0.38)]"
                    : "bg-gradient-to-t from-[#7dd3fc]/80 to-[#bae6fd]/90 hover:from-[#38bdf8] hover:to-[#7dd3fc]"
                }`}
              />
            </div>
          );
        })}
      </div>

      <div className="mt-2 flex items-center gap-3">
        {entries.map(([emotion]) => (
          <div
            key={emotion}
            className={`flex-1 text-center text-xs capitalize ${
              emotion === predictedEmotion ? "font-semibold text-slate-900" : "font-medium text-slate-500"
            }`}
          >
            {emotion}
          </div>
        ))}
      </div>
    </div>
  );
}
