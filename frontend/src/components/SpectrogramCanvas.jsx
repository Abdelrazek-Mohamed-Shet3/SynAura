import { useEffect, useRef } from "react";

/**
 * Renders the 32x100 Log-Mel Spectrogram heatmap with an overlaid
 * Cross-Modal Temporal Attention curve (XAI) and waveform strip.
 */
export default function SpectrogramCanvas({ spectrogram = [], attention = [], waveform = [] }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;

    ctx.clearRect(0, 0, width, height);

    // Background slate-ocean gradient
    const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
    bgGrad.addColorStop(0, "#082032");
    bgGrad.addColorStop(1, "#0d344c");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    const rows = spectrogram.length;
    const cols = rows > 0 ? spectrogram[0].length : 0;
    const specHeight = Math.floor(height * 0.72);

    if (rows > 0 && cols > 0) {
      const cellW = width / cols;
      const cellH = specHeight / rows;

      for (let r = 0; r < rows; r++) {
        // Draw low frequencies at bottom
        const srcRow = rows - 1 - r;
        for (let c = 0; c < cols; c++) {
          const val = Math.max(0, Math.min(1, spectrogram[srcRow][c] ?? 0));
          // Deep navy -> teal -> bright cyan -> warm amber highlight
          let red, green, blue;
          if (val < 0.45) {
            const t = val / 0.45;
            red = Math.round(9 + t * 10);
            green = Math.round(35 + t * 95);
            blue = Math.round(62 + t * 115);
          } else if (val < 0.78) {
            const t = (val - 0.45) / 0.33;
            red = Math.round(19 + t * 37);
            green = Math.round(130 + t * 75);
            blue = Math.round(177 + t * 70);
          } else {
            const t = (val - 0.78) / 0.22;
            red = Math.round(56 + t * 195);
            green = Math.round(205 + t * 35);
            blue = Math.round(247 - t * 110);
          }
          ctx.fillStyle = `rgb(${red},${green},${blue})`;
          ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
      }
    }

    // Temporal Attention Overlay Curve across the spectrogram
    if (attention.length > 1) {
      ctx.save();
      ctx.beginPath();
      attention.forEach((w, idx) => {
        const x = (idx / (attention.length - 1)) * width;
        const y = specHeight - Math.max(0, Math.min(1, w)) * (specHeight - 18) - 8;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      ctx.lineWidth = 2.2;
      ctx.shadowColor = "rgba(56, 189, 248, 0.9)";
      ctx.shadowBlur = 8;
      ctx.stroke();

      // Subtle fill under attention curve
      ctx.lineTo(width, specHeight);
      ctx.lineTo(0, specHeight);
      ctx.closePath();
      const attnFill = ctx.createLinearGradient(0, 0, 0, specHeight);
      attnFill.addColorStop(0, "rgba(255, 255, 255, 0.22)");
      attnFill.addColorStop(1, "rgba(56, 189, 248, 0.02)");
      ctx.fillStyle = attnFill;
      ctx.fill();
      ctx.restore();
    }

    // Bottom Waveform Envelope Strip
    const waveTop = specHeight + 6;
    const waveH = height - waveTop - 6;
    const waveMid = waveTop + waveH / 2;

    ctx.fillStyle = "rgba(6, 24, 38, 0.75)";
    ctx.fillRect(0, specHeight, width, height - specHeight);

    if (waveform.length > 0) {
      const barW = width / waveform.length;
      waveform.forEach((amp, i) => {
        const attn = attention[i] ?? 0.3;
        const h = Math.max(2, amp * (waveH * 0.9));
        ctx.fillStyle = attn > 0.65 ? "#38bdf8" : "rgba(125, 211, 252, 0.55)";
        ctx.fillRect(i * barW + 0.5, waveMid - h / 2, Math.max(1.5, barW - 1.5), h);
      });
    }
  }, [spectrogram, attention, waveform]);

  return (
    <div className="relative w-full overflow-hidden rounded-2xl border border-white/40 bg-[#082032]">
      <canvas
        ref={canvasRef}
        width={680}
        height={230}
        className="block h-[215px] w-full object-cover"
      />
      <div className="pointer-events-none absolute left-3 top-2.5 flex items-center gap-2">
        <span className="rounded-full bg-[#071e2f]/75 px-2.5 py-0.5 text-[11px] font-medium text-sky-200 backdrop-blur-md">
          Log-Mel (64 bins)
        </span>
        <span className="rounded-full bg-white/15 px-2.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-md">
          White Curve = XAI Temporal Attention
        </span>
      </div>
    </div>
  );
}
