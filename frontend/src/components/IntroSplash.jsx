import { useEffect, useState } from "react";
import SynAuraLogo from "./SynAuraLogo";

function HeartSvg({ className = "h-6 w-6", color = "#ef4444" }) {
  return (
    <svg viewBox="0 0 24 24" fill={color} className={className} aria-hidden="true">
      <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z" />
    </svg>
  );
}

const EXIT_HEARTS = [
  { x: "-140px", y: "-190px", r: "-22deg", size: "h-7 w-7", color: "#ef4444", dur: "1.25s", delay: "0.00s", left: "44%", top: "54%" },
  { x: "130px", y: "-210px", r: "24deg", size: "h-8 w-8", color: "#f43f5e", dur: "1.30s", delay: "0.05s", left: "55%", top: "52%" },
  { x: "-55px", y: "-230px", r: "-12deg", size: "h-6 w-6", color: "#dc2626", dur: "1.18s", delay: "0.08s", left: "48%", top: "48%" },
  { x: "60px", y: "-220px", r: "15deg", size: "h-7 w-7", color: "#fb7185", dur: "1.22s", delay: "0.10s", left: "52%", top: "47%" },
  { x: "-190px", y: "-150px", r: "-30deg", size: "h-5 w-5", color: "#f43f5e", dur: "1.32s", delay: "0.12s", left: "40%", top: "56%" },
  { x: "195px", y: "-165px", r: "28deg", size: "h-6 w-6", color: "#ef4444", dur: "1.28s", delay: "0.14s", left: "60%", top: "55%" },
  { x: "-95px", y: "-260px", r: "-18deg", size: "h-5 w-5", color: "#fda4af", dur: "1.40s", delay: "0.16s", left: "46%", top: "45%" },
  { x: "100px", y: "-255px", r: "18deg", size: "h-5 w-5", color: "#e11d48", dur: "1.38s", delay: "0.18s", left: "54%", top: "44%" },
  { x: "-20px", y: "-245px", r: "8deg", size: "h-9 w-9", color: "#ef4444", dur: "1.35s", delay: "0.04s", left: "50%", top: "50%" },
  { x: "-155px", y: "-215px", r: "-24deg", size: "h-4 w-4", color: "#fb7185", dur: "1.26s", delay: "0.20s", left: "43%", top: "49%" },
  { x: "160px", y: "-205px", r: "22deg", size: "h-4 w-4", color: "#f43f5e", dur: "1.24s", delay: "0.22s", left: "57%", top: "50%" },
  { x: "15px", y: "-195px", r: "-10deg", size: "h-6 w-6", color: "#dc2626", dur: "1.20s", delay: "0.15s", left: "51%", top: "56%" },
  { x: "-115px", y: "-165px", r: "-14deg", size: "h-6 w-6", color: "#e11d48", dur: "1.29s", delay: "0.11s", left: "36%", top: "51%" },
  { x: "120px", y: "-170px", r: "16deg", size: "h-6 w-6", color: "#ef4444", dur: "1.31s", delay: "0.09s", left: "64%", top: "51%" },
];

/**
 * Cinema intro sequence:
 * 1) Enter & Charge (0–700ms): Glowing SynAura emblem splits vertically along center seam.
 * 2) Curtain Split (700–1450ms): Left/Right doors + logo halves part outward.
 * 3) Blurred Dedication (~4s: 1100–5100ms): Dimmed/blurred Studio underneath while showing
 *    "تحت إشراف بشمهندسة وفاء محمد ❤️" centered in glowing glass card.
 * 4) Hearts Exit (5100–6200ms): Dimmed veil fades cleanly as red hearts burst & float away.
 */
export default function IntroSplash({ onDone }) {
  const [phase, setPhase] = useState("enter"); // enter -> charge -> split -> dedication -> heartsExit

  useEffect(() => {
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      onDone?.();
      return undefined;
    }

    const t1 = setTimeout(() => setPhase("charge"), 420);
    const t2 = setTimeout(() => setPhase("split"), 720);
    const t3 = setTimeout(() => setPhase("dedication"), 1150);
    const t4 = setTimeout(() => setPhase("heartsExit"), 5150);
    const t5 = setTimeout(() => onDone?.(), 6250);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(t3);
      clearTimeout(t4);
      clearTimeout(t5);
    };
  }, [onDone]);

  const isCharging = phase === "charge";
  const doorsOpen = phase === "split" || phase === "dedication" || phase === "heartsExit";
  const showDedication = phase === "dedication";
  const isExiting = phase === "heartsExit";

  const lockupContent = (
    <div
      className={`flex w-[340px] flex-col items-center justify-center text-center transition-all duration-500 ${
        phase === "enter" ? "scale-95 opacity-95" : "scale-100 opacity-100"
      }`}
    >
      <div className="relative mb-4">
        <div
          className={`absolute -inset-4 rounded-3xl bg-gradient-to-tr from-cyan-400/35 via-teal-300/20 to-indigo-500/35 blur-2xl transition-opacity duration-500 ${
            isCharging ? "opacity-100" : "opacity-75"
          }`}
        />
        <SynAuraLogo className="relative h-28 w-28 drop-shadow-[0_14px_38px_rgba(34,211,238,0.45)] sm:h-32 sm:w-32" />
      </div>
      <div className="bg-gradient-to-r from-sky-200 via-white to-cyan-200 bg-clip-text text-3xl font-extrabold tracking-tight text-transparent sm:text-4xl">
        SynAura
      </div>
      <div className="mt-1.5 text-[11px] font-semibold uppercase tracking-[0.26em] text-cyan-200/80">
        Tri-Modal Cognitive AI
      </div>
    </div>
  );

  return (
    <div
      dir="ltr"
      onClick={() => {
        if (!isExiting) {
          setPhase("heartsExit");
          setTimeout(() => onDone?.(), 1050);
        }
      }}
      className={`fixed inset-0 z-50 overflow-hidden select-none ${
        isExiting ? "pointer-events-none" : "cursor-pointer"
      }`}
      aria-hidden="true"
    >
      {/* Dimmed / Blurred Veil Covering Studio Behind the Doors */}
      <div
        className={`absolute inset-0 transition-all duration-700 ${
          isExiting
            ? "bg-[#050f22]/0 backdrop-blur-0"
            : "bg-[#050f22]/65 backdrop-blur-md"
        }`}
      />

      {/* Center Supervision Tribute ("تحت إشراف بشمهندسة وفاء محمد ❤️") */}
      <div
        dir="rtl"
        className={`absolute inset-0 flex items-center justify-center px-4 transition-all duration-700 ${
          showDedication
            ? "scale-100 opacity-100"
            : isExiting
              ? "scale-105 opacity-0"
              : "scale-90 opacity-0"
        }`}
      >
        <div className="relative flex flex-col items-center rounded-[28px] border border-white/25 bg-[#071a33]/80 px-8 py-7 text-center shadow-[0_24px_70px_rgba(3,12,28,0.65)] backdrop-blur-xl sm:px-12 sm:py-9">
          <div className="mb-3 flex items-center gap-2 rounded-full border border-cyan-300/30 bg-cyan-400/10 px-4 py-1 text-xs font-bold tracking-wide text-cyan-200">
            <SynAuraLogo className="h-5 w-5" />
            <span>SynAura Cognitive Studio</span>
          </div>

          <div className="text-sm font-semibold text-sky-200/85 sm:text-base">
            تحت إشراف
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-center gap-3">
            <span className="text-2xl font-extrabold tracking-tight text-white drop-shadow-[0_2px_12px_rgba(255,255,255,0.2)] sm:text-4xl">
              بشمهندسة وفاء محمد
            </span>
            <span className="relative inline-flex items-center justify-center">
              <span className="absolute -inset-2 rounded-full bg-rose-500/35 blur-md" />
              <HeartSvg
                className="animate-synaura-heartbeat relative h-8 w-8 drop-shadow-[0_0_16px_rgba(244,63,94,0.85)] sm:h-10 sm:w-10"
                color="#ef4444"
              />
            </span>
          </div>
        </div>
      </div>

      {/* Exit Shower of Floating Red Hearts */}
      {isExiting && (
        <div className="pointer-events-none absolute inset-0 overflow-hidden">
          {EXIT_HEARTS.map((h, i) => (
            <div
              key={i}
              className="animate-synaura-heart-float absolute"
              style={{
                left: h.left,
                top: h.top,
                "--hx": h.x,
                "--hy": h.y,
                "--hr": h.r,
                "--hdur": h.dur,
                "--hdelay": h.delay,
              }}
            >
              <HeartSvg
                className={`${h.size} drop-shadow-[0_4px_12px_rgba(239,68,68,0.6)]`}
                color={h.color}
              />
            </div>
          ))}
        </div>
      )}

      {/* Left Sliding Curtain + Left Half of SynAura Logo */}
      <div
        className="absolute inset-y-0 left-0 w-1/2 overflow-hidden"
        style={{
          background:
            "radial-gradient(circle at 100% 50%, rgba(34,211,238,0.22) 0%, transparent 55%), linear-gradient(135deg, #050f22 0%, #0a2542 58%, #0d3c5c 100%)",
          transform: doorsOpen ? "translate3d(-104%, 0, 0)" : "translate3d(0, 0, 0)",
          transition: "transform 780ms cubic-bezier(0.77, 0, 0.175, 1)",
          willChange: "transform",
        }}
      >
        <div className="absolute top-1/2" style={{ left: "100%", transform: "translate(-50%, -50%)" }}>
          {lockupContent}
        </div>
        <div
          className={`absolute inset-y-0 right-0 w-[2px] bg-gradient-to-b from-transparent via-cyan-300 to-transparent transition-opacity duration-300 ${
            isCharging || doorsOpen ? "opacity-90" : "opacity-0"
          }`}
        />
      </div>

      {/* Right Sliding Curtain + Right Half of SynAura Logo */}
      <div
        className="absolute inset-y-0 right-0 w-1/2 overflow-hidden"
        style={{
          background:
            "radial-gradient(circle at 0% 50%, rgba(99,102,241,0.22) 0%, transparent 55%), linear-gradient(225deg, #050f22 0%, #0a2542 58%, #0d3c5c 100%)",
          transform: doorsOpen ? "translate3d(104%, 0, 0)" : "translate3d(0, 0, 0)",
          transition: "transform 780ms cubic-bezier(0.77, 0, 0.175, 1)",
          willChange: "transform",
        }}
      >
        <div className="absolute top-1/2" style={{ left: "0%", transform: "translate(-50%, -50%)" }}>
          {lockupContent}
        </div>
        <div
          className={`absolute inset-y-0 left-0 w-[2px] bg-gradient-to-b from-transparent via-indigo-300 to-transparent transition-opacity duration-300 ${
            isCharging || doorsOpen ? "opacity-90" : "opacity-0"
          }`}
        />
      </div>

      {/* Center Laser Seam Flash */}
      <div
        className={`pointer-events-none absolute inset-y-0 left-1/2 w-[3px] -translate-x-1/2 bg-gradient-to-b from-transparent via-cyan-300 to-transparent blur-[1px] transition-all duration-300 ${
          isCharging ? "scale-y-100 opacity-95" : "scale-y-50 opacity-0"
        }`}
      />
    </div>
  );
}
