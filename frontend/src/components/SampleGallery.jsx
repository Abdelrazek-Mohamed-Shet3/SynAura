import { useMemo, useState } from "react";
import { Play, Sparkles, Volume2 } from "lucide-react";
import { api } from "../api";

const EMOTION_FILTERS = ["all", "neutral", "happy", "sad", "angry", "fear", "surprise"];

const EMOTION_BADGE = {
  neutral: "bg-sky-100 text-sky-800 border-sky-200",
  happy: "bg-emerald-100 text-emerald-800 border-emerald-200",
  sad: "bg-indigo-100 text-indigo-800 border-indigo-200",
  angry: "bg-rose-100 text-rose-800 border-rose-200",
  fear: "bg-amber-100 text-amber-800 border-amber-200",
  surprise: "bg-cyan-100 text-cyan-800 border-cyan-200",
};

/**
 * Card Grid matching the "Moderation" screenshot layout.
 */
export default function SampleGallery({ samples = [], onAnalyzeSample, busyId = null, t = {} }) {
  const [filter, setFilter] = useState("all");
  const [sourceFilter, setSourceFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [playingId, setPlayingId] = useState(null);

  const filtered = useMemo(() => {
    return samples.filter((s) => {
      if (filter !== "all" && s.true_emotion !== filter) return false;
      if (sourceFilter !== "all" && s.source !== sourceFilter) return false;
      if (query.trim()) {
        const q = query.toLowerCase();
        const hay = `${s.true_emotion} ${s.suggested_text} ${s.spoken_transcript} ${s.source}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [samples, filter, sourceFilter, query]);

  const handlePlay = (id) => {
    const audio = new Audio(api.sampleAudioUrl(id));
    setPlayingId(id);
    audio.onended = () => setPlayingId(null);
    audio.onerror = () => setPlayingId(null);
    audio.play().catch(() => setPlayingId(null));
  };

  return (
    <div className="space-y-5">
      {/* Header matching Moderation page */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[28px] font-bold tracking-tight text-slate-900">{t.samplesTitle || "Sample Gallery"}</h1>
          <p className="text-sm text-slate-700/80">
            {t.samplesSub || "Held-out RAVDESS & TESS evaluation clips ready for live Cross-Attention inspection"}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {["all", "RAVDESS", "TESS"].map((src) => (
            <button
              key={src}
              onClick={() => setSourceFilter(src)}
              className={`rounded-full px-4 py-2 text-xs font-semibold transition ${
                sourceFilter === src
                  ? "bg-[#0b131d] text-white shadow-md"
                  : "bg-white/65 text-slate-700 hover:bg-white/85"
              }`}
            >
              {src === "all" ? (t.allDatasets || "All Datasets") : src}
            </button>
          ))}
        </div>
      </div>

      {/* Search + Pill Filter Row */}
      <div className="flex flex-wrap items-center gap-3">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={t.searchSamples || "Search sample transcript or dataset..."}
          className="min-w-[230px] flex-1 rounded-full border border-white/50 bg-white/55 px-4 py-2.5 text-sm text-slate-800 placeholder:text-slate-500 focus:border-sky-400 focus:bg-white/80 focus:outline-none"
        />

        <div className="flex flex-wrap items-center gap-1 rounded-full bg-white/45 p-1 backdrop-blur-md">
          {EMOTION_FILTERS.map((emo) => (
            <button
              key={emo}
              onClick={() => setFilter(emo)}
              className={`rounded-full px-3.5 py-1.5 text-xs font-semibold capitalize transition ${
                filter === emo
                  ? "bg-[#0b131d] text-white shadow-sm"
                  : "text-slate-700 hover:bg-white/60"
              }`}
            >
              {emo}
            </button>
          ))}
        </div>
      </div>

      {/* Cards Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {filtered.map((sample) => (
          <div
            key={sample.id}
            className="glass-card flex flex-col justify-between rounded-[22px] p-3.5 transition hover:-translate-y-0.5 hover:shadow-xl"
          >
            {/* Visual Waveform + Paired Face Thumbnail */}
            <div className="relative mb-3 flex h-36 flex-col justify-between overflow-hidden rounded-2xl bg-gradient-to-br from-[#0a2f44] via-[#125573] to-[#1e7a9c] p-3 text-white">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#0b131d]/75 px-2.5 py-1 text-[11px] font-semibold backdrop-blur-md">
                  <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                  {sample.source}
                </span>
                <span className="rounded-full bg-white/20 px-2 py-0.5 text-[10px] font-semibold backdrop-blur-md">
                  {sample.speaker}
                </span>
              </div>

              <div className="my-1 flex items-center justify-between gap-2.5">
                {sample.face_filename && (
                  <img
                    src={api.sampleFaceUrl(sample.id)}
                    alt={`${sample.true_emotion} face`}
                    className="h-14 w-14 shrink-0 rounded-xl border border-white/50 object-cover shadow"
                  />
                )}
                <div className="flex h-12 flex-1 items-center justify-center gap-1 opacity-85">
                  {[38, 65, 92, 54, 80, 100, 70, 42, 85, 60, 95, 48, 72, 35].map((h, idx) => (
                    <span
                      key={idx}
                      style={{ height: `${h}%` }}
                      className={`w-1.5 rounded-full transition-all ${
                        playingId === sample.id ? "animate-pulse bg-cyan-300" : "bg-sky-200/80"
                      }`}
                    />
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between">
                <span className="rounded-full bg-[#0b131d]/70 px-2.5 py-0.5 text-[11px] font-semibold capitalize">
                  Label: {sample.true_emotion}
                </span>
                <Volume2 className="h-4 w-4 text-sky-200" />
              </div>
            </div>

            {/* Metadata & Transcript */}
            <div className="space-y-2 px-1">
              <div className="flex items-center justify-between gap-2">
                <span className="text-base font-bold capitalize text-slate-900">
                  {sample.true_emotion} Sample
                </span>
                <span
                  className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold capitalize ${
                    EMOTION_BADGE[sample.true_emotion] || "bg-slate-100 text-slate-700"
                  }`}
                >
                  Ground Truth
                </span>
              </div>
              <p className="line-clamp-2 min-h-[36px] text-xs leading-relaxed text-slate-600">
                “{sample.suggested_text}”
              </p>
              <div className="text-[11px] text-slate-500">
                Spoken clip: <span className="font-medium text-slate-700">{sample.spoken_transcript}</span>
              </div>
            </div>

            {/* Action buttons matching Review / Approve pills */}
            <div className="mt-4 flex items-center gap-2">
              <button
                onClick={() => handlePlay(sample.id)}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-full border border-slate-300/80 bg-white/85 py-2 text-xs font-semibold text-slate-800 transition hover:bg-white"
              >
                <Play className="h-3.5 w-3.5" />
                {playingId === sample.id ? (t.playing || "Playing...") : (t.listen || "Listen")}
              </button>
              <button
                disabled={busyId === sample.id}
                onClick={() => onAnalyzeSample(sample)}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-full bg-[#0b131d] py-2 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-60"
              >
                <Sparkles className="h-3.5 w-3.5 text-sky-300" />
                {busyId === sample.id ? (t.running || "Running...") : (t.inspect || "Inspect")}
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
