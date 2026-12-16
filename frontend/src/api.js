const API_BASE = "";

async function request(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => request("/api/health"),
  metrics: () => request("/api/metrics"),
  latentMap: () => request("/api/latent-map"),
  samples: () => request("/api/samples"),
  history: () => request("/api/history?limit=40"),
  deleteHistory: (id) => request(`/api/history/${id}`, { method: "DELETE" }),
  analyzeSample: (id, transcript = null, mode = "auto", noiseSnrDb = null, includeFace = true) => {
    const fd = new FormData();
    if (transcript !== null) fd.append("transcript", transcript);
    fd.append("mode", mode);
    fd.append("include_face", includeFace ? "true" : "false");
    if (noiseSnrDb !== null) fd.append("noise_snr_db", String(noiseSnrDb));
    return request(`/api/samples/${id}/analyze`, { method: "POST", body: fd });
  },
  analyzeUpload: ({ file, faceFile, faceFiles = [], transcript, fallbackTranscript = "", textSource = "manual", mode, sourceType = "upload", autoTranscribe = true, noiseSnrDb = null }) => {
    const fd = new FormData();
    if (file) fd.append("file", file, file.name || "recording.webm");
    if (Array.isArray(faceFiles) && faceFiles.length > 0) {
      faceFiles.forEach((ff) => fd.append("face_files", ff, ff.name || "webcam.jpg"));
    } else if (faceFile) {
      fd.append("face_file", faceFile, faceFile.name || "webcam.jpg");
    }
    fd.append("transcript", transcript || "");
    if (fallbackTranscript) fd.append("fallback_transcript", fallbackTranscript);
    fd.append("text_source", textSource || "manual");
    fd.append("mode", mode || "auto");
    fd.append("source_type", sourceType);
    fd.append("auto_transcribe", autoTranscribe ? "true" : "false");
    if (noiseSnrDb !== null) fd.append("noise_snr_db", String(noiseSnrDb));
    return request("/api/analyze", { method: "POST", body: fd });
  },
  getSpeakerCalibration: () => request("/api/speaker-calibration"),
  calibrateSpeaker: (file) => {
    const fd = new FormData();
    fd.append("file", file, file.name || "calibration.webm");
    return request("/api/speaker-calibration", { method: "POST", body: fd });
  },
  resetSpeakerCalibration: () => request("/api/speaker-calibration", { method: "DELETE" }),
  causalXai: ({ file = null, faceFile = null, sampleId = null, recordId = null, transcript = "", textSource = "manual", mode = "auto", noiseSnrDb = null }) => {
    const fd = new FormData();
    if (file) fd.append("file", file, file.name || "clip.wav");
    if (faceFile) fd.append("face_file", faceFile, faceFile.name || "webcam.jpg");
    if (sampleId) fd.append("sample_id", sampleId);
    if (recordId) fd.append("record_id", String(recordId));
    fd.append("transcript", transcript || "");
    fd.append("text_source", textSource || "manual");
    fd.append("mode", mode || "auto");
    if (noiseSnrDb !== null) fd.append("noise_snr_db", String(noiseSnrDb));
    return request("/api/analyze/causal-xai", { method: "POST", body: fd });
  },
  transcribe: (file) => {
    const fd = new FormData();
    fd.append("file", file, file.name || "recording.webm");
    return request("/api/transcribe", { method: "POST", body: fd });
  },
  analyzeBatchText: (items) =>
    request("/api/analyze/batch-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    }),
  analyzeBatchCsv: (file) => {
    const fd = new FormData();
    fd.append("file", file);
    return request("/api/analyze/batch-csv", { method: "POST", body: fd });
  },
  analyzeBatchAudio: (files) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f, f.name));
    return request("/api/analyze/batch-audio", { method: "POST", body: fd });
  },
  sampleAudioUrl: (id) => `/api/samples/${id}/audio`,
  sampleFaceUrl: (id) => `/api/samples/${id}/face`,
  historyAudioUrl: (id) => `/api/history/${id}/audio`,
  reportPdfUrl: (id) => `/api/history/${id}/report.pdf`,
  reportJsonUrl: (id) => `/api/history/${id}/report.json`,
};
