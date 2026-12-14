import { useEffect, useRef, useState } from "react";
import { Camera, Film, X } from "lucide-react";

/**
 * Live Webcam feed supporting single capture and 4-frame temporal burst smoothing
 * to eliminate blink/micro-jitter artifacts in FaceBranchNet.
 */
export default function LiveWebcamCapture({ stream, onCaptureFrame, onCaptureBurst, onClose, captureRef }) {
  const videoRef = useRef(null);
  const [bursting, setBursting] = useState(false);

  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
    }
  }, [stream]);

  const grabOneFile = (name = "webcam_frame.jpg") =>
    new Promise((resolve) => {
      const video = videoRef.current;
      if (!video || !video.videoWidth) {
        resolve(null);
        return;
      }
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0);
      canvas.toBlob(
        (blob) => {
          resolve(blob ? new File([blob], name, { type: "image/jpeg" }) : null);
        },
        "image/jpeg",
        0.92
      );
    });

  useEffect(() => {
    if (captureRef) {
      captureRef.current = { grabOneFile };
      return () => {
        captureRef.current = null;
      };
    }
  }, [captureRef]);

  const snapSingle = async () => {
    const file = await grabOneFile("webcam_frame.jpg");
    if (file && onCaptureFrame) onCaptureFrame(file);
  };

  const snapBurst = async () => {
    if (bursting) return;
    setBursting(true);
    const frames = [];
    try {
      for (let i = 0; i < 4; i++) {
        const f = await grabOneFile(`webcam_burst_${i + 1}.jpg`);
        if (f) frames.push(f);
        if (i < 3) await new Promise((r) => setTimeout(r, 240));
      }
      if (frames.length > 0) {
        if (onCaptureBurst) await onCaptureBurst(frames);
        else if (onCaptureFrame) await onCaptureFrame(frames[0]);
      }
    } finally {
      setBursting(false);
    }
  };

  return (
    <div className="glass-card flex flex-wrap items-center justify-between gap-4 rounded-[22px] p-4">
      <div className="flex items-center gap-3">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="h-28 w-44 rounded-2xl border border-white/70 bg-slate-900 object-cover shadow-md"
        />
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-bold text-slate-900">
            <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-500" />
            Live Facial Vision Active
          </div>
          <p className="max-w-xs text-[11px] text-slate-600">
            Use 4-Frame Burst to average out blinks, or press Record Live Mic while camera is active for synced Tri-Modal capture.
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          onClick={snapSingle}
          className="inline-flex items-center gap-1.5 rounded-full border border-slate-300/70 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-slate-50"
        >
          <Camera className="h-3.5 w-3.5 text-emerald-600" />
          Single Snap
        </button>
        <button
          disabled={bursting}
          onClick={snapBurst}
          className="inline-flex items-center gap-1.5 rounded-full bg-[#0b131d] px-4 py-2 text-xs font-semibold text-white shadow-md transition hover:bg-slate-800 disabled:opacity-60"
        >
          <Film className="h-3.5 w-3.5 text-emerald-300" />
          {bursting ? "Capturing Burst..." : "4-Frame Burst & Analyze"}
        </button>
        <button
          onClick={onClose}
          className="rounded-full bg-white/80 p-2 text-slate-600 transition hover:bg-white hover:text-rose-600"
          title="Close Camera"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
