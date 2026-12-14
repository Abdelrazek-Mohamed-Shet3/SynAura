import { useEffect, useRef } from "react";

/**
 * Real-time animated WebAudio microphone spectrum/waveform bar strip while recording.
 */
export default function LiveMicVisualizer({ stream }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!stream) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    const ctxAudio = new AudioCtx();
    const source = ctxAudio.createMediaStreamSource(stream);
    const analyser = ctxAudio.createAnalyser();
    analyser.fftSize = 128;
    source.connect(analyser);

    const buffer = new Uint8Array(analyser.frequencyBinCount);
    let rafId = 0;

    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      analyser.getByteFrequencyData(buffer);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const bars = 40;
      const barW = canvas.width / bars;
      for (let i = 0; i < bars; i++) {
        const val = buffer[i] / 255;
        const h = Math.max(4, val * (canvas.height - 6));
        const grad = ctx.createLinearGradient(0, canvas.height - h, 0, canvas.height);
        grad.addColorStop(0, "#22d3ee");
        grad.addColorStop(1, "#0284c7");
        ctx.fillStyle = grad;
        ctx.fillRect(i * barW + 2, (canvas.height - h) / 2, Math.max(3, barW - 4), h);
      }
      rafId = requestAnimationFrame(draw);
    };

    draw();
    return () => {
      cancelAnimationFrame(rafId);
      source.disconnect();
      ctxAudio.close().catch(() => {});
    };
  }, [stream]);

  return (
    <div className="flex items-center gap-3 rounded-2xl border border-rose-300/80 bg-rose-50/85 px-4 py-2.5">
      <span className="h-2.5 w-2.5 animate-ping rounded-full bg-rose-500" />
      <span className="text-xs font-bold text-rose-700">Listening Live...</span>
      <canvas ref={canvasRef} width={360} height={34} className="h-[34px] flex-1 rounded-lg bg-slate-900/90" />
    </div>
  );
}
