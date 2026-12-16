import { useMemo, useState } from "react";
import { ArrowUpRight, FileText, Play, Trash2 } from "lucide-react";
import { api } from "../api";

/**
 * Chronological feed matching the "Announcements" screenshot layout,
 * enhanced with Audio Replay and PDF/JSON Export per run.
 */
export default function HistoryFeed({ items = [], onLoadItem, onDeleteItem, t = {} }) {
  const [tab, setTab] = useState("all");
  const [playingId, setPlayingId] = useState(null);

  const counts = useMemo(() => {
    return {
      all: items.length,
      multimodal: items.filter((i) => i.mode === "multimodal").length,
      sample: items.filter((i) => i.source_type === "sample").length,
      live: items.filter((i) => i.source_type === "mic" || i.source_type === "upload").length,
    };
  }, [items]);

  const visible = useMemo(() => {
    if (tab === "all") return items;
    if (tab === "multimodal") return items.filter((i) => i.mode === "multimodal");
    if (tab === "sample") return items.filter((i) => i.source_type === "sample");
    return items.filter((i) => i.source_type === "mic" || i.source_type === "upload");
  }, [items, tab]);

  const playAudio = (id) => {
    const audio = new Audio(api.historyAudioUrl(id));
    setPlayingId(id);
    audio.onended = () => setPlayingId(null);
    audio.onerror = () => setPlayingId(null);
    audio.play().catch(() => setPlayingId(null));
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[28px] font-bold tracking-tight text-slate-900">{t.historyTitle || "Experiments Log"}</h1>
          <p className="text-sm text-slate-700/80">
            {t.historySub || "Persistent SQLite audit trail with audio replay and executive PDF/JSON reports"}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-1.5 rounded-full bg-white/45 p-1.5 backdrop-blur-md sm:grid-cols-4">
        {[
          { key: "all", label: "All", count: counts.all },
          { key: "multimodal", label: "Multimodal", count: counts.multimodal },
          { key: "sample", label: "Benchmark Samples", count: counts.sample },
          { key: "live", label: "Mic & Uploads", count: counts.live },
        ].map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            className={`flex items-center justify-center gap-2 rounded-full py-2 text-xs font-semibold transition ${
              tab === t.key ? "bg-[#0b131d] text-white shadow-md" : "text-slate-700 hover:bg-white/60"
            }`}
          >
            <span>{t.label}</span>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] ${
                tab === t.key ? "bg-white/20 text-white" : "bg-white/80 text-slate-700"
              }`}
            >
              {t.count}
            </span>
          </button>
        ))}
      </div>

      <div className="space-y-3.5">
        {visible.length === 0 ? (
          <div className="glass-card rounded-[22px] p-8 text-center text-sm text-slate-600">
            No saved experiments in this filter yet. Run a prediction in Live Studio or Sample Gallery.
          </div>
        ) : (
          visible.map((item) => {
            const confPct = Math.round((item.confidence || 0) * 100);
            const dateStr = new Date(item.created_at).toLocaleString([], {
              month: "short",
              day: "numeric",
              hour: "2-digit",
              minute: "2-digit",
            });
            return (
              <div
                key={item.id}
                className="glass-card flex flex-col justify-between gap-4 rounded-[22px] p-5 transition hover:shadow-lg sm:flex-row sm:items-center"
              >
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-base font-bold capitalize text-slate-900">
                      {item.predicted_emotion} — {item.cognitive_state}
                    </span>
                    <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-semibold text-sky-800">
                      {item.mode.replace("_", " ")}
                    </span>
                  </div>

                  <p className="text-sm text-slate-600">
                    {item.transcript ? `“${item.transcript}”` : `Audio clip: ${item.filename}`}
                  </p>

                  <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-slate-500">
                    <span className="rounded-full bg-white/80 px-2.5 py-0.5 font-medium text-slate-700">
                      {item.source_type}
                    </span>
                    <span>{dateStr}</span>
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-24 overflow-hidden rounded-full bg-slate-200">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-sky-500 to-cyan-400"
                          style={{ width: `${confPct}%` }}
                        />
                      </div>
                      <span className="font-semibold text-slate-700">{confPct}% confidence</span>
                    </div>
                    <span>
                      Audio {Math.round(item.audio_pct)}% · Text {Math.round(item.text_pct)}% · Face {Math.round(item.face_pct ?? 0)}%
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 self-end sm:self-center">
                  <span
                    className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                      item.valence <= -0.2
                        ? "bg-rose-100/80 text-rose-700"
                        : item.valence >= 0.2
                          ? "bg-emerald-100/80 text-emerald-700"
                          : "bg-sky-100/80 text-sky-700"
                    }`}
                  >
                    Valence {item.valence >= 0 ? "+" : ""}{item.valence.toFixed(2)}
                  </span>
                  {item.has_audio && (
                    <button
                      onClick={() => playAudio(item.id)}
                      className="inline-flex items-center gap-1 rounded-full bg-white/90 px-3 py-1.5 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white"
                    >
                      <Play className="h-3.5 w-3.5 text-sky-600" />
                      {playingId === item.id ? "Playing..." : "Play"}
                    </button>
                  )}
                  <a
                    href={api.reportPdfUrl(item.id)}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-full bg-white/90 px-3 py-1.5 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white"
                  >
                    <FileText className="h-3.5 w-3.5 text-sky-600" />
                    PDF
                  </a>
                  <button
                    onClick={() => onLoadItem(item)}
                    className="inline-flex items-center gap-1 rounded-full bg-[#0b131d] px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-slate-800"
                  >
                    <ArrowUpRight className="h-3.5 w-3.5" />
                    Open
                  </button>
                  <button
                    onClick={() => onDeleteItem(item.id)}
                    className="rounded-full bg-white/75 p-2 text-slate-500 transition hover:bg-rose-50 hover:text-rose-600"
                    title="Delete record"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
