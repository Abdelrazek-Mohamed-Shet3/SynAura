import { useState } from "react";
import { Cpu, Layers, Sparkles } from "lucide-react";

function EpochCurveChart({ title, series = [], metricKey = "val_macro_f1", color = "#0ea5e9" }) {
  if (!series.length) return null;
  const w = 340;
  const h = 135;
  const pad = 22;
  const vals = series.map((s) => Number(s[metricKey] ?? 0));
  const minV = metricKey.includes("loss") ? 0 : Math.max(0, Math.min(...vals) - 0.1);
  const maxV = metricKey.includes("loss") ? Math.max(...vals, 1.0) : 1.0;

  const points = series
    .map((s, idx) => {
      const x = pad + (idx / Math.max(1, series.length - 1)) * (w - pad * 2);
      const yNorm = (Number(s[metricKey] ?? 0) - minV) / Math.max(maxV - minV, 1e-6);
      const y = h - pad - yNorm * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const last = vals[vals.length - 1] ?? 0;

  return (
    <div className="rounded-2xl bg-white/70 p-3.5">
      <div className="mb-1 flex items-center justify-between text-xs">
        <span className="font-bold text-slate-800">{title}</span>
        <span className="font-semibold text-sky-700">
          Final: {metricKey.includes("loss") ? last.toFixed(3) : `${(last * 100).toFixed(1)}%`}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible">
        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="rgba(148,163,184,0.45)" />
        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="rgba(148,163,184,0.45)" />
        <polyline
          fill="none"
          stroke={color}
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={points}
        />
      </svg>
    </div>
  );
}

/**
 * Deep Learning Benchmark, Ablation Study, Epoch Curves, Per-Class Metrics & Confusion Matrix Lab.
 */
export default function ArchitecturesLab({ metrics, t = {} }) {
  const [selectedMatrix, setSelectedMatrix] = useState("multimodal_fusion");
  const [curveMetric, setCurveMetric] = useState("val_macro_f1");

  if (!metrics) {
    return (
      <div className="glass-card rounded-[22px] p-8 text-center text-sm text-slate-600">
        Loading model benchmarks...
      </div>
    );
  }

  const models = metrics.models || {};
  const labels = metrics.emotion_labels || [];
  const ablation = models.ablation_paired_test || {};
  const histories = metrics.histories || {};

  const activeEval =
    selectedMatrix === "audio_only"
      ? models.audio_only
      : selectedMatrix === "text_only"
      ? models.text_only
      : selectedMatrix === "face_only"
      ? models.face_only
      : models.multimodal_fusion;

  const cm = activeEval?.confusion_matrix || [];
  const perClass = activeEval?.per_class || [];
  const maxCell = Math.max(1, ...cm.flat());

  const cards = [
    {
      title: "AudioBranchNet",
      arch: "ResNet-34 + CMVN + Attentive StatPool + 2L BiGRU + 8D Prosody",
      acc: models.audio_only?.accuracy ?? 0,
      f1: models.audio_only?.macro_f1 ?? 0,
      dataset: `${metrics.dataset_summary?.audio_test ?? 0} held-out clips (RAVDESS+CREMA-D+TESS)`,
    },
    {
      title: "TextBranchNet",
      arch: "Conv1D + 2L BiLSTM + Self-Attention",
      acc: models.text_only?.accuracy ?? 0,
      f1: models.text_only?.macro_f1 ?? 0,
      dataset: `${metrics.dataset_summary?.text_test ?? 0} held-out sentences`,
    },
    {
      title: "FaceBranchNet",
      arch: "ConvNeXt-Tiny + SE + Mixup + Spatial Grad-CAM",
      acc: models.face_only?.accuracy ?? 0,
      f1: models.face_only?.macro_f1 ?? 0,
      dataset: `${metrics.dataset_summary?.face_test ?? 0} held-out FER faces`,
    },
    {
      title: "SynAuraFusionNet",
      arch: "Dual-Head Conflict Detector + Tri-Modal Cross-Attention + 3-Way Gate",
      acc: models.multimodal_fusion?.accuracy ?? 0,
      f1: models.multimodal_fusion?.macro_f1 ?? 0,
      dataset: `${metrics.dataset_summary?.audio_test ?? 0} Tri-Modal test bundles`,
    },
  ];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[28px] font-bold tracking-tight text-slate-900">
            {t.archTitle || "Neural Architectures & Ablation"}
          </h1>
          <p className="text-sm text-slate-700/80">
            {t.archSub || "Verified PyTorch evaluation across real speech clips & NLP emotion corpora"} (
            {metrics.dataset_summary?.audio_total ?? 0} · {metrics.device?.toUpperCase()})
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#0b131d] px-4 py-2 text-xs font-semibold text-white">
          <Cpu className="h-3.5 w-3.5 text-sky-400" />
          Trained in {metrics.training_time_sec}s on {metrics.device}
        </span>
      </div>

      {/* 4 Model KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {cards.map((c, idx) => (
          <div key={c.title} className="glass-card rounded-[22px] p-5">
            <div className="mb-3 flex items-center justify-between">
              <span className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-white text-sky-600 shadow-sm">
                {idx === 3 ? <Sparkles className="h-4 w-4" /> : <Layers className="h-4 w-4" />}
              </span>
              <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-bold text-emerald-700">
                Macro F1 {(c.f1 * 100).toFixed(1)}%
              </span>
            </div>
            <div className="text-3xl font-bold text-slate-900">{(c.acc * 100).toFixed(1)}%</div>
            <div className="mt-0.5 text-sm font-semibold text-slate-800">{c.title}</div>
            <div className="mt-1 text-xs text-slate-500">{c.arch}</div>
            <div className="mt-2 text-[11px] font-medium text-sky-700">{c.dataset}</div>
          </div>
        ))}
      </div>

      {/* Training & Validation Epoch Curves */}
      <div className="glass-card rounded-[22px] p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900">{t.curvesTitle || "Training Convergence Curves"}</h2>
            <p className="text-xs text-slate-500">{t.curvesSub || "Epoch-by-epoch telemetry saved from PyTorch training"}</p>
          </div>
          <div className="flex rounded-full bg-white/70 p-1">
            {[
              { id: "val_macro_f1", label: "Val Macro F1" },
              { id: "val_accuracy", label: "Val Accuracy" },
              { id: "val_loss", label: "Val Loss" },
            ].map((opt) => (
              <button
                key={opt.id}
                onClick={() => setCurveMetric(opt.id)}
                className={`rounded-full px-3 py-1 text-xs font-semibold transition ${
                  curveMetric === opt.id ? "bg-[#0b131d] text-white" : "text-slate-600"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          <EpochCurveChart
            title="AudioBranchNet (20 ep)"
            series={histories.audio_branch || []}
            metricKey={curveMetric}
            color="#0ea5e9"
          />
          <EpochCurveChart
            title="TextBranchNet (10 ep)"
            series={histories.text_branch || []}
            metricKey={curveMetric}
            color="#6366f1"
          />
          <EpochCurveChart
            title="FaceBranchNet (8 ep)"
            series={histories.face_branch || []}
            metricKey={curveMetric}
            color="#10b981"
          />
          <EpochCurveChart
            title="SynAuraFusionNet (10 ep)"
            series={histories.fusion_net || []}
            metricKey={curveMetric}
            color="#06b6d4"
          />
        </div>
      </div>

      {/* Paired Multimodal Ablation + Confusion Matrix */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="glass-card rounded-[22px] p-5 lg:col-span-5">
          <h2 className="text-base font-bold text-slate-900">{t.ablationTitle || "Same-Test-Set Ablation Study"}</h2>
          <p className="mb-4 text-xs text-slate-500">
            {t.ablationSub || "Performance of SynAuraFusionNet when masking one modality vs full Cross-Modal Attention"}
          </p>
          <div className="space-y-4">
            {[
              {
                name: "Face-Only (Masked)",
                val: ablation.fusion_face_only_ablation?.accuracy ?? 0,
                f1: ablation.fusion_face_only_ablation?.macro_f1 ?? 0,
                color: "from-emerald-400 to-teal-500",
              },
              {
                name: "Audio-Only (Masked)",
                val: ablation.fusion_audio_only_ablation?.accuracy ?? 0,
                f1: ablation.fusion_audio_only_ablation?.macro_f1 ?? 0,
                color: "from-sky-400 to-cyan-400",
              },
              {
                name: "Text-Only (Masked)",
                val: ablation.fusion_text_only_ablation?.accuracy ?? 0,
                f1: ablation.fusion_text_only_ablation?.macro_f1 ?? 0,
                color: "from-indigo-400 to-indigo-500",
              },
              {
                name: "Bi-Modal (Audio + Text)",
                val: ablation.bimodal_audio_text?.accuracy ?? 0,
                f1: ablation.bimodal_audio_text?.macro_f1 ?? 0,
                color: "from-sky-500 to-blue-600",
              },
              {
                name: "Full Tri-Modal Fusion",
                val: ablation.multimodal_fusion?.accuracy ?? 0,
                f1: ablation.multimodal_fusion?.macro_f1 ?? 0,
                color: "from-sky-600 to-cyan-500",
              },
            ].map((row) => (
              <div key={row.name} className="space-y-1.5">
                <div className="flex justify-between text-xs font-semibold text-slate-800">
                  <span>{row.name}</span>
                  <span>
                    Acc {(row.val * 100).toFixed(1)}% · F1 {(row.f1 * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded-full bg-slate-200/80">
                  <div
                    style={{ width: `${Math.round(row.val * 100)}%` }}
                    className={`h-full rounded-full bg-gradient-to-r ${row.color}`}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="mt-5 rounded-2xl bg-white/70 p-3.5 text-xs text-slate-700">
            Learned 3-Way Cognitive Gate on Tri-Modal test:{" "}
            <strong className="text-slate-900">
              {Math.round((ablation.avg_audio_gate_weight ?? 0.34) * 100)}% Audio
            </strong>{" "}
            ·{" "}
            <strong className="text-slate-900">
              {Math.round((ablation.avg_text_gate_weight ?? 0.33) * 100)}% Text
            </strong>{" "}
            ·{" "}
            <strong className="text-slate-900">
              {Math.round((ablation.avg_face_gate_weight ?? 0.33) * 100)}% Face
            </strong>
            .
          </div>
        </div>

        <div className="glass-card rounded-[22px] p-5 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900">{t.cmTitle || "Test Set Confusion Matrix & Class F1"}</h2>
              <p className="text-xs text-slate-500">Rows = True Emotion · Columns = Predicted</p>
            </div>
            <div className="flex gap-1 rounded-full bg-white/70 p-1">
              {[
                { id: "multimodal_fusion", label: "Tri-Fusion" },
                { id: "audio_only", label: "Audio" },
                { id: "text_only", label: "Text" },
                { id: "face_only", label: "Face" },
              ].map((m) => (
                <button
                  key={m.id}
                  onClick={() => setSelectedMatrix(m.id)}
                  className={`rounded-full px-3 py-1 text-xs font-semibold transition ${
                    selectedMatrix === m.id
                      ? "bg-[#0b131d] text-white"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-1 text-center text-xs">
              <thead>
                <tr>
                  <th className="p-1 text-left text-[11px] font-semibold text-slate-500">True \ Pred</th>
                  {labels.map((lbl) => (
                    <th key={lbl} className="p-1 font-semibold capitalize text-slate-700">
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.map((row, rIdx) => (
                  <tr key={labels[rIdx] || rIdx}>
                    <td className="p-1.5 text-left font-semibold capitalize text-slate-700">
                      {labels[rIdx]}
                    </td>
                    {row.map((val, cIdx) => {
                      const intensity = val / maxCell;
                      const isDiag = rIdx === cIdx;
                      return (
                        <td
                          key={cIdx}
                          style={{
                            backgroundColor: isDiag
                              ? `rgba(14, 165, 233, ${0.18 + intensity * 0.72})`
                              : `rgba(15, 23, 42, ${0.04 + intensity * 0.25})`,
                          }}
                          className={`rounded-lg py-2 font-semibold ${
                            isDiag && intensity > 0.45 ? "text-white" : "text-slate-800"
                          }`}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Per-Class Precision / Recall / F1 */}
          {perClass.length > 0 && (
            <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
              {perClass.map((pc) => (
                <div key={pc.label} className="rounded-xl bg-white/75 p-2.5 text-center text-[11px]">
                  <div className="font-bold capitalize text-slate-900">{pc.label}</div>
                  <div className="mt-0.5 text-sky-700 font-semibold">
                    F1 {(pc.f1 * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] text-slate-500">
                    P {(pc.precision * 100).toFixed(0)}% · R {(pc.recall * 100).toFixed(0)}%
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
