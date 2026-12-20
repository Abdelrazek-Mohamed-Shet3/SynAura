import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  AudioLines,
  Bell,
  Brain,
  Camera,
  CheckCircle2,
  Cpu,
  Download,
  FileSpreadsheet,
  FileText,
  FolderKanban,
  Image as ImageIcon,
  Languages,
  LayoutGrid,
  Mic,
  Palette,
  Search,
  Sparkles,
  Square,
  Upload,
  Waves,
} from "lucide-react";
import { api } from "./api";
import ArchitecturesLab from "./components/ArchitecturesLab";
import BarChart from "./components/BarChart";
import BatchEvaluator from "./components/BatchEvaluator";
import CircumplexPlot from "./components/CircumplexPlot";
import CrossAttentionHeatmap from "./components/CrossAttentionHeatmap";
import DonutChart from "./components/DonutChart";
import HistoryFeed from "./components/HistoryFeed";
import IntroSplash from "./components/IntroSplash";
import LatentSpaceExplorer from "./components/LatentSpaceExplorer";
import LiveMicVisualizer from "./components/LiveMicVisualizer";
import LiveWebcamCapture from "./components/LiveWebcamCapture";
import SampleGallery from "./components/SampleGallery";
import SessionTrajectory from "./components/SessionTrajectory";
import SpectrogramCanvas from "./components/SpectrogramCanvas";
import SynAuraLogo from "./components/SynAuraLogo";
import { TEXTS } from "./i18n";

const THEMES = {
  ocean:
    "radial-gradient(circle at 12% 18%, rgba(45,212,191,0.34) 0%, transparent 42%), radial-gradient(circle at 82% 15%, rgba(56,189,248,0.32) 0%, transparent 45%), radial-gradient(circle at 75% 84%, rgba(14,116,144,0.55) 0%, transparent 48%), linear-gradient(135deg, #07283a 0%, #0f4c69 45%, #166a89 75%, #093046 100%)",
  cobalt:
    "radial-gradient(circle at 18% 20%, rgba(99,102,241,0.35) 0%, transparent 44%), radial-gradient(circle at 85% 20%, rgba(14,165,233,0.35) 0%, transparent 45%), linear-gradient(135deg, #091834 0%, #103263 50%, #144d7e 100%)",
  emerald:
    "radial-gradient(circle at 15% 20%, rgba(16,185,129,0.32) 0%, transparent 45%), radial-gradient(circle at 85% 22%, rgba(20,184,166,0.32) 0%, transparent 45%), linear-gradient(135deg, #062925 0%, #0d4a46 50%, #12696b 100%)",
};

const CONFLICT_PRESETS = [
  {
    id: "aligned_happy",
    label: "Aligned Happy",
    emotion: "happy",
    text: "I am genuinely thrilled with how well this turned out",
    badge: "Aligned",
  },
  {
    id: "sarcastic_angry",
    label: "Sarcastic Anger",
    emotion: "angry",
    text: "Oh wonderful I am completely thrilled that everything worked perfectly",
    badge: "Conflict",
  },
  {
    id: "masked_sad",
    label: "Masked Sadness",
    emotion: "sad",
    text: "Everything is totally fine and I am feeling great today",
    badge: "Conflict",
  },
  {
    id: "anxious_alert",
    label: "Anxious Alert",
    emotion: "fear",
    text: "We are reviewing the schedule for tomorrow",
    badge: "Prosody",
  },
];

const SNR_LEVELS = [
  { id: null, label: "Clean" },
  { id: 15, label: "15 dB" },
  { id: 5, label: "5 dB" },
  { id: 0, label: "0 dB" },
];

export default function App() {
  const [activePage, setActivePage] = useState("studio");
  const [lang, setLang] = useState("en");
  const [themeKey, setThemeKey] = useState("ocean");
  const [showDiag, setShowDiag] = useState(false);
  const [showSplash, setShowSplash] = useState(true);
  const [splashKey, setSplashKey] = useState(0);

  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [latentMap, setLatentMap] = useState({ points: [], explained_variance_ratio: [] });
  const [samples, setSamples] = useState([]);
  const [history, setHistory] = useState([]);

  const [analysis, setAnalysis] = useState(null);
  const [sessionTurns, setSessionTurns] = useState([]);
  const [causalData, setCausalData] = useState(null);
  const [causalBusy, setCausalBusy] = useState(false);

  const [audioSrc, setAudioSrc] = useState("");
  const [activeSampleId, setActiveSampleId] = useState(null);
  const [transcript, setTranscript] = useState("I am genuinely thrilled with how well this turned out");
  const [textSource, setTextSource] = useState("manual");
  const [mode, setMode] = useState("auto");
  const [noiseSnrDb, setNoiseSnrDb] = useState(null);
  const [autoWhisper, setAutoWhisper] = useState(true);
  const [bottomTab, setBottomTab] = useState("models");
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedFaceFile, setSelectedFaceFile] = useState(null);
  const [selectedFaceFiles, setSelectedFaceFiles] = useState([]);
  const [speakerCalib, setSpeakerCalib] = useState({ calibrated: false, f0_mean_hz: 0 });
  const [calibrating, setCalibrating] = useState(false);

  const [isRecording, setIsRecording] = useState(false);
  const [micStream, setMicStream] = useState(null);
  const [camStream, setCamStream] = useState(null);
  const [busy, setBusy] = useState(false);
  const [busySampleId, setBusySampleId] = useState(null);
  const [error, setError] = useState("");
  const [globalSearch, setGlobalSearch] = useState("");

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const speechRecRef = useRef(null);
  const webcamCtrlRef = useRef(null);

  const t = TEXTS[lang] || TEXTS.en;

  const navGroups = [
    {
      section: t.core,
      items: [
        { id: "studio", label: t.navStudio, icon: LayoutGrid },
        { id: "samples", label: t.navSamples, icon: FolderKanban, badgeKey: "samples" },
        { id: "history", label: t.navHistory, icon: Activity, badgeKey: "history" },
      ],
    },
    {
      section: t.models,
      items: [
        { id: "architectures", label: t.navArch, icon: Brain, badgeKey: "models" },
        { id: "batch", label: t.navBatch, icon: FileSpreadsheet },
      ],
    },
  ];

  const pushSessionTurn = (res) => {
    if (!res?.cognitive_profile) return;
    setSessionTurns((prev) => [
      ...prev.slice(-9),
      {
        emotion: res.predicted_emotion,
        valence: res.cognitive_profile.valence,
        arousal: res.cognitive_profile.arousal,
      },
    ]);
  };

  const refreshHistory = async () => {
    try {
      const h = await api.history();
      setHistory(h.items || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    document.body.style.backgroundImage = THEMES[themeKey] || THEMES.ocean;
  }, [themeKey]);

  useEffect(() => {
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    document.documentElement.lang = lang;
  }, [lang]);

  useEffect(() => {
    (async () => {
      try {
        const [hl, m, lm, s, h, cal] = await Promise.all([
          api.health().catch(() => null),
          api.metrics().catch(() => null),
          api.latentMap().catch(() => ({ points: [], explained_variance_ratio: [] })),
          api.samples().catch(() => ({ samples: [] })),
          api.history().catch(() => ({ items: [] })),
          api.getSpeakerCalibration().catch(() => ({ calibrated: false })),
        ]);
        setHealth(hl);
        setMetrics(m);
        setLatentMap(lm || { points: [], explained_variance_ratio: [] });
        const sampleList = s?.samples || [];
        setSamples(sampleList);
        setHistory(h?.items || []);
        if (cal) setSpeakerCalib(cal);

        if (sampleList.length > 0 && hl?.models_loaded) {
          const happyPick = sampleList.find((x) => x.true_emotion === "happy") || sampleList[0];
          setTranscript(happyPick.suggested_text || happyPick.spoken_transcript);
          setActiveSampleId(happyPick.id);
          const res = await api.analyzeSample(happyPick.id);
          setAnalysis(res);
          pushSessionTurn(res);
          setAudioSrc(res.audio_url || api.sampleAudioUrl(happyPick.id));
          refreshHistory();
        }
      } catch (err) {
        setError(err.message);
      }
    })();
  }, []);

  const searchMatches = useMemo(() => {
    const q = globalSearch.trim().toLowerCase();
    if (!q) return [];
    const matchedSamples = samples
      .filter((s) => `${s.true_emotion} ${s.suggested_text} ${s.source}`.toLowerCase().includes(q))
      .slice(0, 3)
      .map((s) => ({ kind: "sample", id: s.id, title: `${s.true_emotion} (${s.source})`, sub: s.suggested_text, item: s }));
    const matchedHistory = history
      .filter((h) => `${h.predicted_emotion} ${h.transcript} ${h.cognitive_state}`.toLowerCase().includes(q))
      .slice(0, 3)
      .map((h) => ({ kind: "history", id: h.id, title: `${h.predicted_emotion} · #${h.id}`, sub: h.transcript || h.filename, item: h }));
    return [...matchedSamples, ...matchedHistory];
  }, [globalSearch, samples, history]);

  const runAnalysis = async ({
    fileOverride = undefined,
    faceOverride = undefined,
    faceFilesOverride = undefined,
    transcriptOverride = null,
    fallbackTranscriptOverride = "",
    textSourceOverride = null,
    sourceType = "upload",
    snrOverride = undefined,
  } = {}) => {
    setBusy(true);
    setError("");
    setCausalData(null);
    const snr = snrOverride !== undefined ? snrOverride : noiseSnrDb;
    try {
      const fileToSend = fileOverride !== undefined ? fileOverride : selectedFile;
      const faceToSend = faceOverride !== undefined ? faceOverride : selectedFaceFile;
      const faceListToSend = faceFilesOverride !== undefined ? faceFilesOverride : selectedFaceFiles;
      const textToSend = transcriptOverride !== null ? transcriptOverride : transcript;
      const sourceToSend = textSourceOverride !== null ? textSourceOverride : textSource;

      let res;
      if (!fileToSend && !faceToSend && !faceListToSend?.length && activeSampleId && mode !== "text") {
        res = await api.analyzeSample(activeSampleId, textToSend, mode, snr, true);
      } else {
        res = await api.analyzeUpload({
          file: fileToSend,
          faceFile: faceToSend,
          faceFiles: faceListToSend,
          transcript: textToSend,
          fallbackTranscript: fallbackTranscriptOverride,
          textSource: sourceToSend,
          mode,
          sourceType,
          autoTranscribe: autoWhisper,
          noiseSnrDb: snr,
        });
      }
      setAnalysis(res);
      pushSessionTurn(res);
      if (res.transcript && (!textToSend.trim() || res.transcribed_by_asr)) {
        setTranscript(res.transcript);
        if (res.transcribed_by_asr || res.text_source === "asr") {
          setTextSource("asr");
        }
      }
      setAudioSrc(res.audio_url || "");
      await refreshHistory();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSampleAnalyze = async (sample, customText = null, snrOverride = undefined) => {
    setBusySampleId(sample.id);
    setError("");
    setCausalData(null);
    const snr = snrOverride !== undefined ? snrOverride : noiseSnrDb;
    try {
      const textToUse = customText ?? sample.suggested_text;
      const res = await api.analyzeSample(sample.id, textToUse, "auto", snr, true);
      setTranscript(textToUse || sample.spoken_transcript || "");
      setTextSource("manual");
      setSelectedFile(null);
      setSelectedFaceFile(null);
      setActiveSampleId(sample.id);
      setAnalysis(res);
      pushSessionTurn(res);
      setAudioSrc(res.audio_url || api.sampleAudioUrl(sample.id));
      setActivePage("studio");
      await refreshHistory();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusySampleId(null);
    }
  };

  const handleNoiseChange = async (snrVal) => {
    setNoiseSnrDb(snrVal);
    if (selectedFile) {
      await runAnalysis({ snrOverride: snrVal, sourceType: "upload" });
    } else if (activeSampleId) {
      const match = samples.find((s) => s.id === activeSampleId);
      if (match) await handleSampleAnalyze(match, transcript, snrVal);
    }
  };

  const handlePresetClick = async (preset) => {
    const match = samples.find((s) => s.true_emotion === preset.emotion) || samples[0];
    if (!match) {
      setTranscript(preset.text);
      await runAnalysis({ transcriptOverride: preset.text, sourceType: "preset" });
      return;
    }
    await handleSampleAnalyze(match, preset.text);
  };

  const handleRunCausalXai = async () => {
    setCausalBusy(true);
    setError("");
    try {
      const res = await api.causalXai({
        file: selectedFile,
        faceFile: selectedFaceFile,
        sampleId: selectedFile ? null : activeSampleId,
        recordId: !selectedFile && !activeSampleId ? analysis?.id : null,
        transcript,
        textSource,
        mode,
        noiseSnrDb,
      });
      setCausalData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setCausalBusy(false);
    }
  };

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const wasSample = Boolean(activeSampleId);
    setSelectedFile(file);
    setActiveSampleId(null);
    const shouldClear = autoWhisper || wasSample;
    if (shouldClear) setTranscript("");
    const nextSource = autoWhisper ? "asr" : "manual";
    setTextSource(nextSource);
    await runAnalysis({
      fileOverride: file,
      transcriptOverride: shouldClear ? "" : transcript,
      textSourceOverride: nextSource,
      sourceType: "upload",
    });
  };

  const handleFaceFileChange = async (e) => {
    const face = e.target.files?.[0];
    if (!face) return;
    setSelectedFaceFile(face);
    setSelectedFaceFiles([face]);
    setActiveSampleId(null);
    await runAnalysis({ faceOverride: face, faceFilesOverride: [face], sourceType: "face_upload" });
  };

  const toggleWebcam = async () => {
    if (camStream) {
      camStream.getTracks().forEach((tr) => tr.stop());
      setCamStream(null);
      return;
    }
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 } });
      setCamStream(stream);
    } catch {
      setError("Camera permission denied or unavailable. You can upload a face photo instead.");
    }
  };

  const handleWebcamSnap = async (faceFile) => {
    setSelectedFaceFile(faceFile);
    setSelectedFaceFiles([faceFile]);
    setActiveSampleId(null);
    await runAnalysis({ faceOverride: faceFile, faceFilesOverride: [faceFile], sourceType: "webcam" });
  };

  const handleWebcamBurst = async (frames) => {
    if (!frames?.length) return;
    setSelectedFaceFile(frames[0]);
    setSelectedFaceFiles(frames);
    setActiveSampleId(null);
    await runAnalysis({ faceOverride: frames[0], faceFilesOverride: frames, sourceType: "webcam_burst" });
  };

  const runSpeakerCalibration = async () => {
    if (calibrating || isRecording) return;
    setError("");
    setCalibrating(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      const chunks = [];
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        try {
          const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
          const file = new File([blob], "calibration.webm", { type: blob.type });
          const res = await api.calibrateSpeaker(file);
          setSpeakerCalib(res);
        } catch (err) {
          setError(err.message);
        } finally {
          setCalibrating(false);
        }
      };
      rec.start();
      setTimeout(() => {
        if (rec.state === "recording") rec.stop();
      }, 2800);
    } catch {
      setCalibrating(false);
      setError("Microphone permission needed for 3s neutral speaker calibration.");
    }
  };

  const handleResetCalibration = async () => {
    const res = await api.resetSpeakerCalibration().catch(() => ({ calibrated: false }));
    setSpeakerCalib(res);
  };

  const toggleRecording = async () => {
    if (isRecording) {
      setIsRecording(false);
      // Slight 140ms tail cushion preserves final spoken syllables before stopping the mic
      setTimeout(() => {
        try {
          speechRecRef.current?.stop();
        } catch {
          // ignore
        }
        mediaRecorderRef.current?.stop();
      }, 140);
      return;
    }

    setError("");
    setTranscript("");
    setTextSource("asr");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      setMicStream(stream);
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];
      const burstFrames = [];
      let burstTimer = null;
      let capturedTranscript = "";

      const grabBurstFrame = async () => {
        if (webcamCtrlRef.current?.grabOneFile && burstFrames.length < 4) {
          const f = await webcamCtrlRef.current.grabOneFile(`mic_sync_frame_${burstFrames.length + 1}.jpg`);
          if (f) burstFrames.push(f);
        }
      };

      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        if (burstTimer) clearInterval(burstTimer);
        await grabBurstFrame();
        stream.getTracks().forEach((tr) => tr.stop());
        setMicStream(null);
        const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        const file = new File([blob], "live_mic.webm", { type: blob.type });
        setSelectedFile(file);
        setActiveSampleId(null);
        setTextSource("asr");
        if (burstFrames.length > 0) {
          setSelectedFaceFile(burstFrames[0]);
          setSelectedFaceFiles(burstFrames);
        }
        const preferWhisper = Boolean(autoWhisper && health?.asr_available);
        await runAnalysis({
          fileOverride: file,
          faceOverride: burstFrames[0] ?? selectedFaceFile,
          faceFilesOverride: burstFrames.length > 0 ? burstFrames : selectedFaceFiles,
          transcriptOverride: preferWhisper ? "" : capturedTranscript,
          fallbackTranscriptOverride: capturedTranscript,
          textSourceOverride: "asr",
          sourceType: "mic",
        });
      };

      if (webcamCtrlRef.current?.grabOneFile) {
        grabBurstFrame();
        burstTimer = setInterval(grabBurstFrame, 650);
      }

      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRec) {
        const rec = new SpeechRec();
        rec.lang = "en-US";
        rec.interimResults = true;
        rec.continuous = true;
        rec.onresult = (event) => {
          const txt = Array.from(event.results)
            .map((r) => r[0].transcript)
            .join(" ")
            .trim();
          if (txt) {
            capturedTranscript = txt;
            setTranscript(txt);
          }
        };
        rec.onerror = () => {};
        rec.start();
        speechRecRef.current = rec;
      }

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
    } catch {
      setError("Microphone access denied or unavailable. Upload an audio file or pick a sample clip.");
    }
  };

  const handleDeleteHistory = async (id) => {
    await api.deleteHistory(id);
    refreshHistory();
  };

  const handleLoadHistoryItem = (item) => {
    if (item.payload) {
      setAnalysis(item.payload);
      setTranscript(item.transcript || "");
      setAudioSrc(item.audio_url || "");
      setCausalData(null);
      setActivePage("studio");
    }
  };

  const badgeCount = (key) => {
    if (key === "samples") return samples.length || 0;
    if (key === "history") return history.length || 0;
    if (key === "models") return 4;
    return null;
  };

  const cycleTheme = () => {
    const order = ["ocean", "cobalt", "emerald"];
    setThemeKey(order[(order.indexOf(themeKey) + 1) % order.length]);
  };

  const confPct = analysis ? `${Math.round(analysis.confidence * 100)}%` : "—";
  const cog = analysis?.cognitive_profile;
  const mod = analysis?.modality_contribution;
  const conflict = analysis?.conflict_analysis;
  const tel = analysis?.telemetry;
  const faceTel = analysis?.face_telemetry;
  const comp = analysis?.model_comparison || {};

  const handleSplashDone = useCallback(() => setShowSplash(false), []);

  return (
    <div dir={lang === "ar" ? "rtl" : "ltr"} className="min-h-screen p-3 sm:p-5">
      {showSplash && <IntroSplash key={splashKey} onDone={handleSplashDone} />}
      <div className="mx-auto flex max-w-[1460px] flex-col gap-4 lg:flex-row">
        {/* Left Frosted Glass Sidebar */}
        <aside className="glass-sidebar flex w-full shrink-0 flex-col justify-between rounded-[28px] p-4 text-white lg:w-[248px]">
          <div>
            <button
              type="button"
              onClick={() => {
                setSplashKey((k) => k + 1);
                setShowSplash(true);
              }}
              title="Replay split-logo intro"
              className="mb-6 flex w-full items-center gap-3 rounded-2xl bg-white/10 p-3 text-left transition hover:bg-white/15"
            >
              <SynAuraLogo className="h-10 w-10 shrink-0 drop-shadow-[0_6px_18px_rgba(34,211,238,0.45)]" />
              <div>
                <div className="text-sm font-bold tracking-tight">SynAura</div>
                <div className="text-[11px] text-sky-200/80">{t.brandSub}</div>
              </div>
            </button>

            <div className="space-y-5">
              {navGroups.map((group) => (
                <div key={group.section}>
                  <div className="mb-2 px-3 text-[10px] font-bold tracking-[0.14em] text-sky-200/55">
                    {group.section}
                  </div>
                  <div className="space-y-1">
                    {group.items.map((item) => {
                      const Icon = item.icon;
                      const active = activePage === item.id;
                      const badge = item.badgeKey ? badgeCount(item.badgeKey) : null;
                      return (
                        <button
                          key={item.id}
                          onClick={() => setActivePage(item.id)}
                          className={`flex w-full items-center justify-between rounded-2xl px-3.5 py-2.5 text-left text-[13px] font-medium transition ${
                            active
                              ? "bg-gradient-to-r from-[#0ea5e9] to-[#22d3ee] font-semibold text-white shadow-[0_6px_20px_rgba(14,165,233,0.42)]"
                              : "text-sky-100/80 hover:bg-white/10 hover:text-white"
                          }`}
                        >
                          <span className="flex items-center gap-2.5">
                            <Icon className="h-4 w-4" />
                            <span>{item.label}</span>
                          </span>
                          {badge !== null && (
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                active ? "bg-white/25 text-white" : "bg-white/15 text-sky-100"
                              }`}
                            >
                              {badge}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-6 rounded-2xl bg-white/10 p-3.5">
            <div className="mb-2 flex items-center justify-between text-[11px]">
              <span className="text-sky-100/80">PyTorch Tri-Modal</span>
              <span className="font-semibold text-cyan-300">
                {health?.models_loaded ? `${(health.device || "mps").toUpperCase()} Ready` : "Loading"}
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/15">
              <div className="h-full w-4/5 rounded-full bg-gradient-to-r from-sky-400 to-emerald-300" />
            </div>
            <div className="mt-2 text-[10px] text-sky-200/70">
              {health?.asr_available ? "Audio + Text + Face + Whisper" : "4 Nets · 6 Emotions"}
            </div>
          </div>
        </aside>

        {/* Right Workspace Column */}
        <div className="flex min-w-0 flex-1 flex-col gap-4">
          {/* Top Floating Glass Bar */}
          <header className="glass-sidebar relative z-20 flex flex-wrap items-center justify-between gap-3 rounded-[24px] px-4 py-2.5 text-white">
            <div className="relative flex min-w-[220px] flex-1 max-w-md items-center">
              <Search className="pointer-events-none absolute left-3.5 h-4 w-4 text-sky-200/70" />
              <input
                value={globalSearch}
                onChange={(e) => setGlobalSearch(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && globalSearch.trim()) {
                    const phrase = globalSearch.trim();
                    setTranscript(phrase);
                    setGlobalSearch("");
                    setActivePage("studio");
                    runAnalysis({ transcriptOverride: phrase, sourceType: "search" });
                  }
                }}
                placeholder={t.searchPlaceholder}
                className="w-full rounded-full border border-white/15 bg-white/10 py-2 pl-10 pr-12 text-xs text-white placeholder:text-sky-100/55 focus:border-sky-300/60 focus:outline-none"
              />
              <span className="absolute right-3 rounded-md bg-white/15 px-1.5 py-0.5 text-[10px] text-sky-100/80">
                ↵
              </span>

              {searchMatches.length > 0 && (
                <div className="absolute left-0 right-0 top-11 z-30 rounded-2xl border border-white/25 bg-[#082436]/95 p-2 shadow-2xl backdrop-blur-xl">
                  {searchMatches.map((m) => (
                    <button
                      key={`${m.kind}-${m.id}`}
                      onClick={() => {
                        setGlobalSearch("");
                        if (m.kind === "sample") handleSampleAnalyze(m.item);
                        else handleLoadHistoryItem(m.item);
                      }}
                      className="flex w-full items-center justify-between rounded-xl px-3 py-2 text-left text-xs hover:bg-white/10"
                    >
                      <div>
                        <div className="font-semibold capitalize text-white">{m.title}</div>
                        <div className="line-clamp-1 text-[11px] text-sky-200/75">{m.sub}</div>
                      </div>
                      <span className="rounded-full bg-white/15 px-2 py-0.5 text-[10px] uppercase">
                        {m.kind}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="flex items-center gap-2">
              <span className="hidden items-center gap-1.5 rounded-full bg-white/10 px-3 py-1.5 text-xs font-medium text-sky-100 xl:inline-flex">
                <Cpu className="h-3.5 w-3.5 text-cyan-300" />
                {metrics?.models?.multimodal_fusion
                  ? `Tri-Fusion ${(metrics.models.multimodal_fusion.accuracy * 100).toFixed(1)}%`
                  : "Tri-Modal DL"}
              </span>

              <button
                onClick={cycleTheme}
                title={`Theme: ${themeKey}`}
                className="flex h-9 w-9 items-center justify-center rounded-full bg-white/10 text-sky-100 transition hover:bg-white/20"
              >
                <Palette className="h-4 w-4" />
              </button>

              <button
                onClick={() => setLang((l) => (l === "en" ? "ar" : "en"))}
                title="Switch EN / AR"
                className="inline-flex h-9 items-center gap-1 rounded-full bg-white/10 px-3 text-xs font-semibold text-white transition hover:bg-white/20"
              >
                <Languages className="h-3.5 w-3.5 text-cyan-300" />
                {lang.toUpperCase()}
              </button>

              <button
                onClick={toggleRecording}
                title="Quick Live Mic"
                className={`flex h-9 w-9 items-center justify-center rounded-full shadow-md transition ${
                  isRecording
                    ? "animate-pulse bg-rose-500 text-white"
                    : "bg-gradient-to-tr from-sky-400 via-cyan-300 to-teal-300 text-slate-900 hover:scale-105"
                }`}
              >
                {isRecording ? <Square className="h-3.5 w-3.5" /> : <Sparkles className="h-4 w-4" />}
              </button>

              <div className="relative">
                <button
                  onClick={() => setShowDiag((v) => !v)}
                  className="flex h-9 w-9 items-center justify-center rounded-full bg-white text-slate-900 shadow-sm transition hover:bg-sky-50"
                  title="System Diagnostics"
                >
                  <Bell className="h-4 w-4" />
                </button>
                {showDiag && (
                  <div className="absolute right-0 top-11 z-30 w-64 rounded-2xl border border-white/30 bg-[#082436]/95 p-3.5 text-xs text-white shadow-2xl backdrop-blur-xl">
                    <div className="mb-2 font-bold text-cyan-300">SynAura Tri-Modal Diagnostics</div>
                    <div className="space-y-1.5 text-[11px] text-sky-100">
                      <div>Device: <strong>{health?.device?.toUpperCase() || "MPS"}</strong></div>
                      <div>PyTorch Nets: <strong>{health?.models_loaded ? "4 Loaded (A/T/V/F)" : "Pending"}</strong></div>
                      <div>Offline Whisper ASR: <strong>{health?.asr_available ? "Active (MLX)" : "Browser Only"}</strong></div>
                      <div>Latent PCA Points: <strong>{latentMap.points?.length || 0}</strong></div>
                      <div>Saved Runs: <strong>{history.length}</strong></div>
                    </div>
                  </div>
                )}
              </div>

              <div className="flex items-center gap-2 rounded-full bg-white/10 py-1 pl-1.5 pr-3">
                <div className="flex h-7 w-7 items-center justify-center rounded-full bg-sky-400 text-[11px] font-bold text-slate-900">
                  AS
                </div>
                <div className="hidden text-left leading-tight sm:block">
                  <div className="text-xs font-semibold">Abdelrazek Sheta</div>
                  <div className="text-[10px] text-sky-200/75">SynAura DL</div>
                </div>
              </div>
            </div>
          </header>

          {/* Main Frosted Content Shell */}
          <main className="glass-shell flex-1 rounded-[28px] p-5 sm:p-6">
            {error && (
              <div className="mb-4 rounded-2xl border border-rose-300 bg-rose-50/90 px-4 py-2.5 text-xs font-medium text-rose-800">
                {error}
              </div>
            )}

            {activePage === "studio" && (
              <div className="space-y-5">
                {/* Header Row */}
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h1 className="text-[28px] font-bold tracking-tight text-slate-900">
                      {t.studioTitle}
                    </h1>
                    <p className="text-sm text-slate-800/75">{t.studioSub}</p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {analysis?.id && (
                      <>
                        <a
                          href={api.reportPdfUrl(analysis.id)}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1.5 rounded-full border border-white/70 bg-white/85 px-3.5 py-2 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white"
                        >
                          <FileText className="h-3.5 w-3.5 text-sky-600" />
                          {t.exportPdf}
                        </a>
                        <a
                          href={api.reportJsonUrl(analysis.id)}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1.5 rounded-full border border-white/70 bg-white/85 px-3.5 py-2 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white"
                        >
                          <Download className="h-3.5 w-3.5 text-slate-600" />
                          {t.exportJson}
                        </a>
                      </>
                    )}

                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-white/70 bg-white/85 px-3.5 py-2 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white">
                      <Upload className="h-3.5 w-3.5" />
                      {t.uploadAudio}
                      <input
                        type="file"
                        accept="audio/*,.wav,.mp3,.webm,.m4a,.ogg"
                        className="hidden"
                        onChange={handleFileChange}
                      />
                    </label>

                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-white/70 bg-white/85 px-3.5 py-2 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-white">
                      <ImageIcon className="h-3.5 w-3.5 text-emerald-600" />
                      {t.uploadFace}
                      <input
                        type="file"
                        accept="image/*"
                        className="hidden"
                        onChange={handleFaceFileChange}
                      />
                    </label>

                    <button
                      onClick={toggleWebcam}
                      className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-2 text-xs font-semibold shadow-sm transition ${
                        camStream
                          ? "bg-emerald-600 text-white hover:bg-emerald-700"
                          : "border border-white/70 bg-white/85 text-slate-800 hover:bg-white"
                      }`}
                    >
                      <Camera className="h-3.5 w-3.5" />
                      {t.openCam}
                    </button>

                    <button
                      disabled={calibrating || isRecording}
                      onClick={runSpeakerCalibration}
                      className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-2 text-xs font-semibold shadow-sm transition ${
                        calibrating
                          ? "animate-pulse bg-amber-500 text-white"
                          : speakerCalib?.calibrated
                          ? "border border-emerald-300 bg-emerald-50 text-emerald-800"
                          : "border border-white/70 bg-white/85 text-slate-800 hover:bg-white"
                      }`}
                      title="Record 3s calm neutral speech to adapt pitch & loudness baseline"
                    >
                      <Waves className="h-3.5 w-3.5 text-sky-600" />
                      {calibrating
                        ? "Calibrating 3s..."
                        : speakerCalib?.calibrated
                        ? `Calibrated ${Math.round(speakerCalib.f0_mean_hz)}Hz`
                        : "Calibrate Voice"}
                    </button>
                    {speakerCalib?.calibrated && (
                      <button
                        onClick={handleResetCalibration}
                        className="rounded-full bg-white/80 px-2 py-1 text-[11px] font-bold text-slate-500 hover:text-rose-600"
                        title="Clear Speaker Calibration"
                      >
                        ×
                      </button>
                    )}

                    <button
                      onClick={toggleRecording}
                      className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-xs font-semibold text-white shadow-md transition ${
                        isRecording
                          ? "animate-pulse bg-rose-600 hover:bg-rose-700"
                          : "bg-[#0b131d] hover:bg-slate-800"
                      }`}
                    >
                      {isRecording ? <Square className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5 text-sky-300" />}
                      {isRecording ? t.stopMic : t.recordMic}
                    </button>
                  </div>
                </div>

                {/* Live Mic & Live Webcam Panels */}
                {isRecording && micStream && <LiveMicVisualizer stream={micStream} />}
                {camStream && (
                  <LiveWebcamCapture
                    stream={camStream}
                    captureRef={webcamCtrlRef}
                    onCaptureFrame={handleWebcamSnap}
                    onCaptureBurst={handleWebcamBurst}
                    onClose={toggleWebcam}
                  />
                )}

                {/* Transcript + Mode + SNR Noise Stress + Audio Player Strip */}
                <div className="glass-card space-y-3 rounded-[22px] p-3.5">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <input
                      value={transcript}
                      onChange={(e) => {
                        setTranscript(e.target.value);
                        setTextSource("manual");
                      }}
                      placeholder="Enter spoken or test transcript..."
                      className="min-w-[230px] flex-1 rounded-full border border-white/80 bg-white/85 px-4 py-2 text-sm text-slate-800 placeholder:text-slate-400 focus:border-sky-400 focus:outline-none"
                    />

                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-white/75 px-3 py-1.5 text-[11px] font-semibold text-slate-700">
                      <input
                        type="checkbox"
                        checked={autoWhisper}
                        onChange={(e) => setAutoWhisper(e.target.checked)}
                        className="accent-sky-600"
                      />
                      {t.autoWhisper}
                    </label>

                    <div className="flex flex-wrap items-center gap-1 rounded-full bg-slate-200/60 p-1">
                      {[
                        { id: "auto", label: "Auto Fusion" },
                        { id: "audio", label: "Audio" },
                        { id: "text", label: "Text" },
                        { id: "face", label: "Face" },
                      ].map((m) => (
                        <button
                          key={m.id}
                          onClick={() => setMode(m.id)}
                          className={`rounded-full px-3 py-1 text-xs font-semibold transition ${
                            mode === m.id ? "bg-[#0b131d] text-white shadow-sm" : "text-slate-600 hover:text-slate-900"
                          }`}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>

                    <button
                      disabled={busy}
                      onClick={() => runAnalysis({ sourceType: selectedFile || selectedFaceFile ? "upload" : "text" })}
                      className="inline-flex items-center gap-1.5 rounded-full bg-gradient-to-r from-[#0ea5e9] to-[#0284c7] px-5 py-2 text-xs font-semibold text-white shadow-md transition hover:brightness-110 disabled:opacity-60"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      {busy ? t.analyzing : t.analyze}
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200/60 pt-2.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] font-bold text-slate-600">{t.conflictLab}</span>
                      {CONFLICT_PRESETS.map((p) => (
                        <button
                          key={p.id}
                          onClick={() => handlePresetClick(p)}
                          className="inline-flex items-center gap-1 rounded-full bg-white/85 px-2.5 py-1 text-[11px] font-semibold text-slate-800 shadow-sm transition hover:bg-white"
                        >
                          <span>{p.label}</span>
                          <span
                            className={`rounded-full px-1.5 py-0.2 text-[9px] font-bold ${
                              p.badge === "Conflict"
                                ? "bg-rose-100 text-rose-700"
                                : "bg-sky-100 text-sky-700"
                            }`}
                          >
                            {p.badge}
                          </span>
                        </button>
                      ))}
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[11px] font-bold text-slate-600">{t.noiseLabel}</span>
                      <div className="flex items-center gap-1 rounded-full bg-slate-200/60 p-0.5">
                        {SNR_LEVELS.map((lvl) => (
                          <button
                            key={String(lvl.id)}
                            onClick={() => handleNoiseChange(lvl.id)}
                            className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold transition ${
                              noiseSnrDb === lvl.id
                                ? "bg-[#0b131d] text-white shadow-sm"
                                : "text-slate-600 hover:text-slate-900"
                            }`}
                          >
                            {lvl.id === null ? t.cleanAudio : lvl.label}
                          </button>
                        ))}
                      </div>

                      {audioSrc && <audio controls src={audioSrc} className="h-8 max-w-[200px]" />}
                    </div>
                  </div>
                </div>

                {/* Cognitive Dissonance & Conflict Banner */}
                {conflict?.applicable && (
                  <div
                    className={`flex flex-wrap items-center justify-between gap-3 rounded-[20px] border px-4 py-3 text-xs backdrop-blur-md ${
                      conflict.is_conflict
                        ? "border-amber-300/90 bg-amber-50/90 text-amber-950"
                        : "border-emerald-200/80 bg-emerald-50/80 text-emerald-950"
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      {conflict.is_conflict ? (
                        <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
                      ) : (
                        <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                      )}
                      <div>
                        <span className="font-bold">{conflict.status}: </span>
                        <span>{conflict.verdict}</span>
                      </div>
                    </div>
                    <span className="rounded-full bg-white/90 px-3 py-1 font-bold text-slate-800 shadow-sm">
                      Dissonance {conflict.dissonance_score}%
                    </span>
                  </div>
                )}

                {/* 4 Frosted KPI Cards */}
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                  <div className="glass-card rounded-[22px] p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <span className="flex h-8 w-8 items-center justify-center rounded-full bg-white text-slate-700 shadow-sm">
                        <Brain className="h-4 w-4" />
                      </span>
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                          analysis?.confidence_status === "uncertain"
                            ? "bg-amber-100 text-amber-800"
                            : "bg-emerald-100 text-emerald-700"
                        }`}
                      >
                        {analysis?.confidence_status === "uncertain" ? `${confPct} Uncertain` : `${confPct} conf`}
                      </span>
                    </div>
                    <div className="text-2xl font-bold capitalize text-slate-900">
                      {analysis ? t.emotions[analysis.predicted_emotion] || analysis.predicted_emotion : "—"}
                    </div>
                    <div className="mt-1 text-xs font-semibold text-slate-700">{t.kpiEmotion}</div>
                    <div className="text-[11px] text-slate-500">
                      {lang === "ar" ? cog?.display_ar : cog?.display_en || "Run a clip or phrase"}
                    </div>
                  </div>

                  <div className="glass-card rounded-[22px] p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <span className="flex h-8 w-8 items-center justify-center rounded-full bg-white text-slate-700 shadow-sm">
                        <Activity className="h-4 w-4" />
                      </span>
                      <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-bold text-sky-800">
                        Arousal {cog ? Math.round(cog.arousal * 100) : 0}%
                      </span>
                    </div>
                    <div className="text-base font-bold leading-snug text-slate-900">
                      {cog?.cognitive_state || "—"}
                    </div>
                    <div className="mt-1 text-xs font-semibold text-slate-700">{t.kpiCognitive}</div>
                    <div className="text-[11px] text-slate-500">
                      Valence: {cog ? `${cog.valence >= 0 ? "+" : ""}${cog.valence.toFixed(2)} (${cog.valence <= -0.2 ? "Negative" : cog.valence >= 0.2 ? "Positive" : "Neutral"})` : "—"}
                    </div>
                  </div>

                  <div className="glass-card rounded-[22px] p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <span className="flex h-8 w-8 items-center justify-center rounded-full bg-white text-slate-700 shadow-sm">
                        <Waves className="h-4 w-4" />
                      </span>
                      <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
                        {analysis?.mode?.replace("_", " ") || "idle"}
                      </span>
                    </div>
                    <div className="text-2xl font-bold text-slate-900">
                      {mod ? `${mod.agreement_pct}%` : "—"}
                    </div>
                    <div className="mt-1 text-xs font-semibold text-slate-700">{t.kpiAgreement}</div>
                    <div className="text-[11px] text-slate-500">
                      A {mod?.audio_pct ?? 0}% · T {mod?.text_pct ?? 0}% · F {mod?.face_pct ?? 0}%
                    </div>
                  </div>

                  <div className="glass-card rounded-[22px] p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <span className="flex h-8 w-8 items-center justify-center rounded-full bg-white text-slate-700 shadow-sm">
                        <AudioLines className="h-4 w-4" />
                      </span>
                      {tel?.speech_rate_sps > 0 && (
                        <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
                          {tel.speech_rate_sps} syll/s
                        </span>
                      )}
                    </div>
                    <div className="text-2xl font-bold text-slate-900">
                      {tel?.pitch_mean_hz
                        ? `F0 ${Math.round(tel.pitch_mean_hz)} Hz`
                        : tel?.spectral_centroid_hz
                        ? `${Math.round(tel.spectral_centroid_hz)} Hz`
                        : "Vision/Text"}
                    </div>
                    <div className="mt-1 text-xs font-semibold text-slate-700">{t.kpiCentroid}</div>
                    <div className="text-[11px] text-slate-500">
                      Centroid {tel?.spectral_centroid_hz ? `${Math.round(tel.spectral_centroid_hz)} Hz` : "—"} ·{" "}
                      {tel?.duration_sec ?? 0}s
                      {tel?.speaker_calibrated && (
                        <span className="ml-1 font-semibold text-emerald-700">
                          · Δ{tel.pitch_delta_hz >= 0 ? "+" : ""}{tel.pitch_delta_hz}Hz
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {(faceTel?.warning || tel?.warning) && (
                  <div className="rounded-2xl border border-amber-300 bg-amber-50/90 px-4 py-2 text-xs font-semibold text-amber-900">
                    {faceTel?.warning || tel?.warning}
                  </div>
                )}

                {/* Middle Cockpit: Left (Bars + Spectrogram + Face Grad-CAM) | Right (Donut + Circumplex) */}
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                  <div className="space-y-4 lg:col-span-8">
                    <div className="glass-card rounded-[22px] p-5">
                      <div className="mb-2 flex items-center justify-between">
                        <div>
                          <h2 className="text-base font-bold text-slate-900">{t.emotionsDistTitle}</h2>
                          <p className="text-xs text-slate-500">{t.emotionsDistSub}</p>
                        </div>
                      </div>
                      <BarChart
                        probabilities={analysis?.probabilities || {}}
                        predictedEmotion={analysis?.predicted_emotion || ""}
                      />
                    </div>

                    <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
                      <div className={`glass-card rounded-[22px] p-5 ${faceTel?.gradcam_overlay ? "md:col-span-8" : "md:col-span-12"}`}>
                        <div className="mb-2.5">
                          <h2 className="text-base font-bold text-slate-900">{t.specTitle}</h2>
                          <p className="text-xs text-slate-500">{t.specSub}</p>
                        </div>
                        <SpectrogramCanvas
                          spectrogram={tel?.spectrogram || []}
                          attention={analysis?.xai?.temporal_attention || []}
                          waveform={tel?.waveform || []}
                        />
                      </div>

                      {faceTel?.gradcam_overlay && (
                        <div className="glass-card flex flex-col justify-between rounded-[22px] p-4 md:col-span-4">
                          <div className="flex items-center justify-between">
                            <div>
                              <h3 className="text-sm font-bold text-slate-900">Facial Grad-CAM</h3>
                              <p className="text-[11px] text-slate-500">Spatial Vision XAI</p>
                            </div>
                            <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-700">
                              {faceTel.frames_locked > 1
                                ? `${faceTel.frames_locked}/${faceTel.frames_analyzed} Burst Locked`
                                : faceTel.face_detected
                                ? "Face Locked"
                                : "Crop"}
                            </span>
                          </div>
                          <img
                            src={faceTel.gradcam_overlay}
                            alt="Facial Grad-CAM"
                            className="my-2 aspect-square w-full rounded-2xl border border-white/70 object-cover shadow-md"
                          />
                          <div className="text-center text-[11px] font-semibold capitalize text-slate-700">
                            FaceBranch: {comp.face_only?.emotion || "—"} (
                            {comp.face_only ? `${Math.round(comp.face_only.confidence * 100)}%` : "—"})
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right Column: 3-Way Modality Gate Donut + Russell's 2D Valence-Arousal Circumplex */}
                  <div className="flex flex-col gap-4 lg:col-span-4">
                    <div className="glass-card flex flex-col justify-between rounded-[22px] p-5">
                      <div>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h2 className="text-base font-bold text-slate-900">{t.gateTitle}</h2>
                          {analysis?.transcript && (analysis?.text_source === "asr" || (analysis?.text_reliability ?? 1) < 0.7) && (
                            <span className="rounded-full bg-amber-100/90 px-2.5 py-0.5 text-[10px] font-semibold text-amber-800">
                              Voice-First Guard · {Math.round((analysis?.text_reliability ?? 1) * 100)}% Text Trust
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-slate-500">{t.gateSub}</p>
                      </div>
                      <div className="my-2 flex justify-center">
                        <DonutChart
                          audioPct={mod?.audio_pct ?? 34}
                          textPct={mod?.text_pct ?? 33}
                          facePct={mod?.face_pct ?? 33}
                        />
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <div className="glass-card-subtle rounded-2xl p-2 text-center">
                          <div className="text-sm font-bold text-slate-900">
                            {comp.audio_only ? `${Math.round(comp.audio_only.confidence * 100)}%` : "—"}
                          </div>
                          <div className="text-[10px] font-medium capitalize text-slate-500">
                            Audio: {comp.audio_only?.emotion || "off"}
                          </div>
                        </div>
                        <div className="glass-card-subtle rounded-2xl p-2 text-center">
                          <div className="text-sm font-bold text-slate-900">
                            {comp.text_only ? `${Math.round(comp.text_only.confidence * 100)}%` : "—"}
                          </div>
                          <div className="text-[10px] font-medium capitalize text-slate-500">
                            Text: {comp.text_only?.emotion || "off"}
                          </div>
                        </div>
                        <div className="glass-card-subtle rounded-2xl p-2 text-center">
                          <div className="text-sm font-bold text-emerald-700">
                            {comp.face_only ? `${Math.round(comp.face_only.confidence * 100)}%` : "—"}
                          </div>
                          <div className="text-[10px] font-medium capitalize text-slate-500">
                            Face: {comp.face_only?.emotion || "off"}
                          </div>
                        </div>
                        <div className="glass-card-subtle rounded-2xl p-2 text-center">
                          <div className="text-sm font-bold text-sky-700">
                            {comp.multimodal_fusion ? `${Math.round(comp.multimodal_fusion.confidence * 100)}%` : "—"}
                          </div>
                          <div className="text-[10px] font-medium capitalize text-slate-500">
                            Fusion: {comp.multimodal_fusion?.emotion || "—"}
                          </div>
                        </div>
                      </div>
                    </div>

                    <div className="glass-card flex flex-col items-center justify-between rounded-[22px] p-5">
                      <div className="w-full">
                        <h2 className="text-base font-bold text-slate-900">{t.circumplexTitle}</h2>
                        <p className="text-xs text-slate-500">{t.circumplexSub}</p>
                      </div>
                      <CircumplexPlot
                        valence={cog?.valence ?? 0}
                        arousal={cog?.arousal ?? 0.3}
                        emotion={analysis?.predicted_emotion || "neutral"}
                        accentHex={cog?.accent_hex || "#0ea5e9"}
                      />
                    </div>
                  </div>
                </div>

                {/* 2D Cross-Modal Attention Matrix + Temporal Timeline */}
                <CrossAttentionHeatmap
                  matrixData={analysis?.xai?.cross_attention_matrix || {}}
                  timeline={analysis?.timeline || []}
                  t={t}
                />

                {/* 2D Latent Embedding Space + Session Cognitive Trajectory */}
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <LatentSpaceExplorer
                    latentMap={latentMap}
                    livePoint={analysis?.latent_point || null}
                    liveEmotion={analysis?.predicted_emotion || "neutral"}
                    title={t.latentTitle}
                    subtitle={t.latentSub}
                  />
                  <SessionTrajectory
                    turns={sessionTurns}
                    title={t.trajectoryTitle}
                    subtitle={t.trajectorySub}
                    onClear={() => setSessionTurns([])}
                  />
                </div>

                {/* Bottom Card: 4-Model Breakdown, Word Attention & Causal Occlusion XAI */}
                <div className="glass-card rounded-[22px] p-5">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-base font-bold text-slate-900">{t.breakdownTitle}</h2>
                      <p className="text-xs text-slate-500">{t.breakdownSub}</p>
                    </div>
                    <div className="flex flex-wrap rounded-full bg-slate-200/70 p-1">
                      {[
                        { id: "models", label: "4 Models" },
                        { id: "xai", label: t.tabWordAttn },
                        { id: "causal", label: t.tabCausal },
                      ].map((tabItem) => (
                        <button
                          key={tabItem.id}
                          onClick={() => {
                            setBottomTab(tabItem.id);
                            if (tabItem.id === "causal" && !causalData && !causalBusy) {
                              handleRunCausalXai();
                            }
                          }}
                          className={`rounded-full px-3.5 py-1 text-xs font-semibold transition ${
                            bottomTab === tabItem.id ? "bg-[#0b131d] text-white" : "text-slate-600"
                          }`}
                        >
                          {tabItem.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {bottomTab === "models" && (
                    <div className="divide-y divide-slate-200/70">
                      {[
                        {
                          tag: "AU",
                          name: "AudioBranchNet",
                          desc: "ResNet-34 + CMVN + StatPool + 2L BiGRU + 8D Prosody",
                          data: comp.audio_only,
                          color: "bg-sky-100 text-sky-700",
                        },
                        {
                          tag: "TX",
                          name: "TextBranchNet",
                          desc: "Word Embedding + Multi-Scale Conv1D + 2L BiLSTM + Self-Attention",
                          data: comp.text_only,
                          color: "bg-indigo-100 text-indigo-700",
                        },
                        {
                          tag: "FV",
                          name: "FaceBranchNet",
                          desc: "ConvNeXt-Tiny + SE + Spatial Attention + Grad-CAM",
                          data: comp.face_only,
                          color: "bg-emerald-100 text-emerald-700",
                        },
                        {
                          tag: "FN",
                          name: "SynAuraFusionNet",
                          desc: "Dual-Head Conflict + Tri-Modal Cross-Attention + 3-Way Gate",
                          data: comp.multimodal_fusion,
                          color: "bg-cyan-100 text-cyan-800",
                        },
                      ].map((row) => (
                        <div
                          key={row.name}
                          className="flex flex-wrap items-center justify-between gap-3 py-3"
                        >
                          <div className="flex items-center gap-3">
                            <div
                              className={`flex h-9 w-9 items-center justify-center rounded-full text-xs font-bold ${row.color}`}
                            >
                              {row.tag}
                            </div>
                            <div>
                              <div className="text-sm font-semibold text-slate-900">{row.name}</div>
                              <div className="text-xs text-slate-500">{row.desc}</div>
                            </div>
                          </div>

                          <div className="flex items-center gap-3">
                            <span className="rounded-full bg-white px-3 py-1 text-xs font-semibold capitalize text-slate-800 shadow-sm">
                              {row.data ? row.data.emotion : "Modality Disabled"}
                            </span>
                            <span className="w-14 text-right text-sm font-bold text-slate-900">
                              {row.data ? `${Math.round(row.data.confidence * 100)}%` : "—"}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {bottomTab === "xai" && (
                    <div className="space-y-3">
                      <p className="text-xs text-slate-600">
                        Words highlighted in deeper sky-cyan received the highest Self-Attention weights from{" "}
                        <strong>TextBranchNet &amp; SynAuraFusionNet</strong>:
                      </p>
                      <div className="flex flex-wrap gap-2 rounded-2xl bg-white/70 p-4">
                        {(analysis?.xai?.word_attentions || []).length === 0 ? (
                          <span className="text-xs text-slate-500">
                            No transcript tokens provided.
                          </span>
                        ) : (
                          analysis.xai.word_attentions.map((item, idx) => (
                            <span
                              key={`${item.token}-${idx}`}
                              style={{
                                backgroundColor: `rgba(14, 165, 233, ${0.08 + item.weight * 0.65})`,
                              }}
                              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                                item.weight > 0.55 ? "text-white shadow-sm" : "text-slate-800"
                              }`}
                            >
                              <span>{item.token}</span>
                              <span className="text-[10px] opacity-80">{Math.round(item.weight * 100)}%</span>
                            </span>
                          ))
                        )}
                      </div>
                    </div>
                  )}

                  {bottomTab === "causal" && (
                    <div className="space-y-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="text-xs text-slate-600">
                          True <strong>Leave-One-Out Causal Perturbation</strong>: measures exact confidence shift when each word or acoustic third is masked out.
                        </p>
                        <button
                          onClick={handleRunCausalXai}
                          disabled={causalBusy}
                          className="rounded-full bg-[#0b131d] px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-60"
                        >
                          {causalBusy ? t.runningCausal : t.runCausal}
                        </button>
                      </div>

                      {causalData && (
                        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                          <div className="rounded-2xl bg-white/70 p-4 space-y-2">
                            <div className="text-xs font-bold text-slate-800">
                              Word Occlusion Impact (Target: {causalData.target_emotion}, Base {causalData.base_confidence_pct}%)
                            </div>
                            {(causalData.word_impacts || []).length === 0 ? (
                              <div className="text-xs text-slate-500">No transcript tokens to occlude.</div>
                            ) : (
                              causalData.word_impacts.map((w, idx) => (
                                <div key={`${w.token}-${idx}`} className="flex items-center gap-2 text-xs">
                                  <span className="w-24 truncate font-semibold text-slate-800">{w.token}</span>
                                  <div className="flex-1 h-2 rounded-full bg-slate-200 overflow-hidden">
                                    <div
                                      style={{ width: `${Math.min(100, w.importance * 2.5)}%` }}
                                      className="h-full rounded-full bg-gradient-to-r from-sky-500 to-rose-500"
                                    />
                                  </div>
                                  <span className={`w-14 text-right font-mono font-bold ${w.delta_pct < 0 ? "text-rose-600" : "text-emerald-600"}`}>
                                    {w.delta_pct > 0 ? `+${w.delta_pct}%` : `${w.delta_pct}%`}
                                  </span>
                                </div>
                              ))
                            )}
                          </div>

                          <div className="rounded-2xl bg-white/70 p-4 space-y-2">
                            <div className="text-xs font-bold text-slate-800">Acoustic Segment Masking Impact</div>
                            {(causalData.audio_impacts || []).length === 0 ? (
                              <div className="text-xs text-slate-500">No audio signal to mask.</div>
                            ) : (
                              causalData.audio_impacts.map((a) => (
                                <div key={a.segment} className="flex items-center gap-2 text-xs">
                                  <span className="w-28 font-semibold text-slate-800">{a.segment}</span>
                                  <div className="flex-1 h-2 rounded-full bg-slate-200 overflow-hidden">
                                    <div
                                      style={{ width: `${Math.min(100, a.importance * 2.5)}%` }}
                                      className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-amber-500"
                                    />
                                  </div>
                                  <span className={`w-14 text-right font-mono font-bold ${a.delta_pct < 0 ? "text-rose-600" : "text-emerald-600"}`}>
                                    {a.delta_pct > 0 ? `+${a.delta_pct}%` : `${a.delta_pct}%`}
                                  </span>
                                </div>
                              ))
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            {activePage === "samples" && (
              <SampleGallery
                samples={samples}
                onAnalyzeSample={handleSampleAnalyze}
                busyId={busySampleId}
                t={t}
              />
            )}

            {activePage === "history" && (
              <HistoryFeed
                items={history}
                onLoadItem={handleLoadHistoryItem}
                onDeleteItem={handleDeleteHistory}
                t={t}
              />
            )}

            {activePage === "architectures" && <ArchitecturesLab metrics={metrics} t={t} />}

            {activePage === "batch" && <BatchEvaluator t={t} />}
          </main>
        </div>
      </div>
    </div>
  );
}
