import { useState } from "react";
import { AudioLines, Play, Upload } from "lucide-react";
import { api } from "../api";

const DEFAULT_BATCH_LINES = [
  "I am so thrilled we finished the neural architecture on time!",
  "This constant delay is completely frustrating and unacceptable.",
  "I am terrified something might go wrong during the live presentation.",
  "Please place the quarterly summary on the conference desk.",
  "I feel exhausted and hopeless after reading those results.",
  "Wait what?! I never expected this to actually work on the first run!",
].join("\n");

export default function BatchEvaluator({ t = {} }) {
  const [textBlock, setTextBlock] = useState(DEFAULT_BATCH_LINES);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runTextBatch = async () => {
    setLoading(true);
    setError("");
    try {
      const items = textBlock
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean)
        .map((transcript) => ({ transcript }));
      const data = await api.analyzeBatchText(items);
      setResults(data.results || []);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCsvUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const data = await api.analyzeBatchCsv(file);
      setResults(data.results || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleAudioBatch = async (e) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setLoading(true);
    setError("");
    try {
      const data = await api.analyzeBatchAudio(files);
      setResults(data.results || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[28px] font-bold tracking-tight text-slate-900">{t.batchTitle || "Batch Evaluator"}</h1>
          <p className="text-sm text-slate-700/80">
            {t.batchSub || "Evaluate multi-utterance text, CSV datasets, or multiple audio clips at once"}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-full bg-white/80 px-4 py-2 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white">
            <AudioLines className="h-3.5 w-3.5 text-sky-600" />
            {t.batchAudioBtn || "Batch Audio Files"}
            <input type="file" multiple accept="audio/*,.wav,.mp3,.webm,.m4a" className="hidden" onChange={handleAudioBatch} />
          </label>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-full bg-white/80 px-4 py-2 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white">
            <Upload className="h-3.5 w-3.5" />
            {t.batchCsvBtn || "Upload CSV"}
            <input type="file" accept=".csv" className="hidden" onChange={handleCsvUpload} />
          </label>
        </div>
      </div>

      <div className="glass-card rounded-[22px] p-5 space-y-3">
        <div className="flex items-center justify-between">
          <span className="text-sm font-bold text-slate-900">Utterance Batch (one sentence per line)</span>
          <button
            onClick={runTextBatch}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-full bg-[#0b131d] px-4 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5 text-sky-300" />
            {loading ? "Evaluating..." : (t.batchRunBtn || "Run Batch Inference")}
          </button>
        </div>
        <textarea
          value={textBlock}
          onChange={(e) => setTextBlock(e.target.value)}
          rows={5}
          className="w-full rounded-2xl border border-slate-200/80 bg-white/80 p-3.5 text-sm text-slate-800 focus:border-sky-400 focus:outline-none"
        />
        {error && <p className="text-xs font-medium text-rose-600">{error}</p>}
      </div>

      {results.length > 0 && (
        <div className="glass-card overflow-hidden rounded-[22px] p-5">
          <h2 className="mb-3 text-base font-bold text-slate-900">
            Batch Results ({results.length} items)
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200/80 text-slate-500">
                  <th className="py-2.5 pr-3">Source / Transcript</th>
                  <th className="py-2.5 px-3">Emotion</th>
                  <th className="py-2.5 px-3">Confidence</th>
                  <th className="py-2.5 px-3">Cognitive State</th>
                  <th className="py-2.5 pl-3">Valence / Arousal</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/60">
                {results.map((r) => (
                  <tr key={r.index} className="hover:bg-white/50">
                    <td className="max-w-md py-3 pr-3 font-medium text-slate-800">
                      <span className="mr-2 rounded bg-slate-200/70 px-1.5 py-0.5 text-[10px] text-slate-600">
                        {r.filename}
                      </span>
                      “{r.transcript}”
                    </td>
                    <td className="py-3 px-3">
                      <span className="rounded-full bg-sky-100 px-2.5 py-0.5 font-semibold capitalize text-sky-800">
                        {r.predicted_emotion}
                      </span>
                    </td>
                    <td className="py-3 px-3 font-semibold text-slate-900">
                      {Math.round(r.confidence * 100)}%
                    </td>
                    <td className="py-3 px-3 text-slate-600">{r.cognitive_state}</td>
                    <td className="py-3 pl-3 text-slate-600">
                      {r.valence >= 0 ? "+" : ""}
                      {r.valence.toFixed(2)} / {r.arousal.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
