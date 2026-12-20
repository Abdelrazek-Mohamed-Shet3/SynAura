import { useEffect, useRef, useState } from "react";
import SynAuraLogo from "./SynAuraLogo";

function GlossyHeartSvg({ className = "h-8 w-8", idPrefix = "main" }) {
  const gradId = `heart-grad-${idPrefix}`;
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <defs>
        <linearGradient id={gradId} x1="4" y1="3" x2="28" y2="29" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ff6b8b" />
          <stop offset="48%" stopColor="#f43f5e" />
          <stop offset="100%" stopColor="#be123c" />
        </linearGradient>
      </defs>
      <path
        fill={`url(#${gradId})`}
        d="M16 28.4l-1.9-1.72C6.9 20.12 2.4 16.05 2.4 11.08 2.4 7.02 5.58 3.9 9.6 3.9c2.28 0 4.46 1.07 6.4 2.75C17.94 4.97 20.12 3.9 22.4 3.9c4.02 0 7.2 3.12 7.2 7.18 0 4.97-4.5 9.04-11.7 15.6L16 28.4z"
      />
      <path
        fill="#ffffff"
        fillOpacity="0.34"
        d="M9.6 6.2c-2.3 0-4.1 1.7-4.4 4.0-.1.5.5.8.8.4.8-1.1 2.0-1.9 3.6-2.1 1.1-.1 1.9-.6 2.1-1.3.2-.6-.5-1.0-2.1-1.0z"
      />
    </svg>
  );
}

const AMBIENT_HEARTS = [
  { left: "16%", top: "26%", size: "h-4 w-4", ax: "-6px", ay: "-12px", dur: "3.1s", delay: "0.1s" },
  { left: "84%", top: "25%", size: "h-5 w-5", ax: "8px", ay: "-14px", dur: "3.4s", delay: "0.4s" },
  { left: "14%", top: "70%", size: "h-3.5 w-3.5", ax: "6px", ay: "-11px", dur: "2.9s", delay: "0.6s" },
  { left: "85%", top: "69%", size: "h-4 w-4", ax: "-7px", ay: "-12px", dur: "3.2s", delay: "0.2s" },
];

const EXIT_HEARTS = [
  { x: "-160px", y: "-200px", r: "-22deg", size: "h-7 w-7", dur: "1.20s", delay: "0.00s", left: "44%", top: "54%" },
  { x: "155px", y: "-210px", r: "24deg", size: "h-8 w-8", dur: "1.25s", delay: "0.04s", left: "55%", top: "52%" },
  { x: "-60px", y: "-240px", r: "-14deg", size: "h-6 w-6", dur: "1.15s", delay: "0.07s", left: "48%", top: "48%" },
  { x: "65px", y: "-230px", r: "16deg", size: "h-7 w-7", dur: "1.18s", delay: "0.09s", left: "52%", top: "47%" },
  { x: "-210px", y: "-160px", r: "-28deg", size: "h-5 w-5", dur: "1.28s", delay: "0.11s", left: "38%", top: "55%" },
  { x: "215px", y: "-165px", r: "26deg", size: "h-6 w-6", dur: "1.24s", delay: "0.13s", left: "62%", top: "55%" },
  { x: "-105px", y: "-265px", r: "-18deg", size: "h-5 w-5", dur: "1.32s", delay: "0.15s", left: "45%", top: "45%" },
  { x: "110px", y: "-260px", r: "18deg", size: "h-5 w-5", dur: "1.30s", delay: "0.17s", left: "55%", top: "44%" },
  { x: "-10px", y: "-255px", r: "8deg", size: "h-9 w-9", dur: "1.28s", delay: "0.03s", left: "50%", top: "50%" },
  { x: "-170px", y: "-220px", r: "-20deg", size: "h-4 w-4", dur: "1.22s", delay: "0.18s", left: "42%", top: "49%" },
  { x: "175px", y: "-215px", r: "20deg", size: "h-4 w-4", dur: "1.20s", delay: "0.20s", left: "58%", top: "50%" },
  { x: "18px", y: "-195px", r: "-10deg", size: "h-6 w-6", dur: "1.18s", delay: "0.12s", left: "51%", top: "56%" },
];

/**
 * GPU-composited Split-Curtain & English Supervision Intro:
 * - Uses useRef for onDone + empty [] effect deps so parent re-renders NEVER restart timers.
 * - Uses clip-path: inset(...) + transform: translate3d(...) so halves align pixel-perfectly without jitter.
 * - Fades opacity of a static backdrop-blur layer instead of animating blur radius (prevents browser lag).
 */
export default function IntroSplash({ onDone }) {
  const [phase, setPhase] = useState("enter"); // enter -> charge -> split -> dedication -> heartsExit
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;

  useEffect(() => {
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      onDoneRef.current?.();
      return undefined;
    }

    const t1 = setTimeout(() => setPhase("charge"), 400);
    const t2 = setTimeout(() => setPhase("split"), 680);
    const t3 = setTimeout(() => setPhase("dedication"), 1020);
    const t4 = setTimeout(() => setPhase("heartsExit"), 5020);
    const t5 = setTimeout(() => onDoneRef.current?.(), 6250);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(t3);
      clearTimeout(t4);
      clearTimeout(t5);
    };
  }, []);

  const isCharging = phase === "charge";
  const doorsOpen = phase === "split" || phase === "dedication" || phase === "heartsExit";
  const showDedication = phase === "dedication";
  const isExiting = phase === "heartsExit";

  const lockup = (
    <div className="flex flex-col items-center justify-center text-center">
      <div
        className="relative mb-4 rounded-3xl p-1"
        style={{
          background: "radial-gradient(circle, rgba(34,211,238,0.28) 0%, transparent 72%)",
        }}
      >
        <SynAuraLogo className="h-28 w-28 sm:h-32 sm:w-32" />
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
          setTimeout(() => onDoneRef.current?.(), 1050);
        }
      }}
      className={`fixed inset-0 z-50 overflow-hidden select-none ${
        isExiting ? "pointer-events-none" : "cursor-pointer"
      }`}
      aria-hidden="true"
    >
      {/* Dimmed Blurred Veil Over Studio — GPU opacity fade ONLY (no animated blur lag) */}
      <div
        className="absolute inset-0 bg-[#040c1a]/65 backdrop-blur-md"
        style={{
          opacity: isExiting ? 0 : 1,
          transition: "opacity 700ms ease-out",
          willChange: "opacity",
        }}
      />

      {/* Creative English Glass Supervision Showcase (~4s) */}
      <div
        className="absolute inset-0 flex items-center justify-center px-5"
        style={{
          opacity: showDedication ? 1 : 0,
          transform: showDedication
            ? "translate3d(0, 0, 0) scale(1)"
            : isExiting
              ? "translate3d(0, -10px, 0) scale(1.03)"
              : "translate3d(0, 10px, 0) scale(0.96)",
          transition: "opacity 550ms ease-out, transform 550ms cubic-bezier(0.22, 1, 0.36, 1)",
          willChange: "opacity, transform",
        }}
      >
        <div
          className="relative w-full max-w-[600px]"
          style={{
            background:
              "radial-gradient(circle at 15% 15%, rgba(34,211,238,0.18) 0%, transparent 45%), radial-gradient(circle at 85% 85%, rgba(244,63,94,0.20) 0%, transparent 45%)",
          }}
        >
          {/* Ambient drifting mini-hearts */}
          {showDedication &&
            AMBIENT_HEARTS.map((ah, idx) => (
              <div
                key={idx}
                className="animate-synaura-ambient pointer-events-none absolute z-20"
                style={{
                  left: ah.left,
                  top: ah.top,
                  "--ax": ah.ax,
                  "--ay": ah.ay,
                  "--adur": ah.dur,
                  "--adelay": ah.delay,
                  willChange: "transform, opacity",
                }}
              >
                <GlossyHeartSvg className={ah.size} idPrefix={`amb-${idx}`} />
              </div>
            ))}

          {/* Iridescent Silk-Glass Rim */}
          <div className="relative rounded-[40px] bg-gradient-to-br from-cyan-300/45 via-rose-300/35 to-indigo-400/45 p-[1.5px] shadow-[0_28px_70px_rgba(2,10,24,0.65)]">
            <div className="relative overflow-hidden rounded-[38.5px] bg-gradient-to-b from-[#132b47]/90 via-[#0a213b]/90 to-[#071429]/95 px-8 pb-8 pt-12 text-center sm:px-14 sm:pb-10 sm:pt-14">
              <div className="pointer-events-none absolute inset-x-10 top-0 h-[1px] bg-gradient-to-r from-transparent via-white/60 to-transparent" />

              <svg
                viewBox="0 0 400 70"
                fill="none"
                className="pointer-events-none absolute inset-x-0 top-0 mx-auto w-[85%] opacity-35"
              >
                <path
                  d="M20 55 C120 10, 280 10, 380 55"
                  stroke="url(#arc-top)"
                  strokeWidth="1.2"
                  strokeDasharray="4 6"
                />
                <defs>
                  <linearGradient id="arc-top" x1="20" y1="0" x2="380" y2="0" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stopColor="#22d3ee" stopOpacity="0" />
                    <stop offset="50%" stopColor="#fda4af" stopOpacity="0.9" />
                    <stop offset="100%" stopColor="#818cf8" stopOpacity="0" />
                  </linearGradient>
                </defs>
              </svg>

              <div className="mb-3 flex items-center justify-center gap-3">
                <span className="h-[1px] w-10 bg-gradient-to-r from-transparent to-rose-300/70 sm:w-14" />
                <span className="text-[11px] font-semibold uppercase tracking-[0.34em] text-rose-200/90">
                  Supervised By
                </span>
                <span className="h-[1px] w-10 bg-gradient-to-l from-transparent to-cyan-300/70 sm:w-14" />
              </div>

              <div className="flex flex-wrap items-center justify-center gap-3.5">
                <h2 className="bg-gradient-to-r from-white via-rose-50 to-cyan-100 bg-clip-text text-3xl font-extrabold tracking-tight text-transparent sm:text-[42px] sm:leading-tight">
                  Eng. Wafaa Mohamed
                </h2>
                <span className="relative inline-flex items-center justify-center">
                  <span
                    className="pointer-events-none absolute -inset-3 rounded-full"
                    style={{ background: "radial-gradient(circle, rgba(244,63,94,0.45) 0%, transparent 70%)" }}
                  />
                  <GlossyHeartSvg
                    className="animate-synaura-heartbeat relative h-9 w-9 sm:h-11 sm:w-11"
                    idPrefix="hero"
                  />
                </span>
              </div>

              <p
                className="mx-auto mt-3 max-w-md text-sm italic leading-relaxed text-sky-100/80 sm:text-[15px]"
                style={{ fontFamily: 'Georgia, "Times New Roman", serif' }}
              >
                Guided with inspiring mentorship, care, and creative vision — powering SynAura&apos;s journey.
              </p>

              <div className="mt-5 flex items-center justify-center gap-2 text-[10px] font-semibold uppercase tracking-[0.26em] text-cyan-200/65">
                <span>SynAura Studio</span>
                <span className="h-1 w-1 rounded-full bg-rose-400" />
                <span>Cognitive Affective AI</span>
              </div>

              <div className="mx-auto mt-5 h-[2px] w-44 overflow-hidden rounded-full bg-white/10">
                {showDedication && (
                  <div className="animate-synaura-progress h-full w-full bg-gradient-to-r from-cyan-300 via-rose-400 to-indigo-400" />
                )}
              </div>
            </div>
          </div>

          <div className="pointer-events-none absolute -top-7 left-1/2 -translate-x-1/2">
            <div className="rounded-2xl bg-gradient-to-br from-cyan-300/60 via-white/40 to-rose-400/60 p-[1.5px] shadow-[0_10px_28px_rgba(34,211,238,0.35)]">
              <div className="rounded-[15px] bg-[#07142b] p-1.5">
                <SynAuraLogo className="h-11 w-11" />
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Exit Shower of GPU Floating Hearts */}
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
                willChange: "transform, opacity",
              }}
            >
              <GlossyHeartSvg className={h.size} idPrefix={`exit-${i}`} />
            </div>
          ))}
        </div>
      )}

      {/* Left Clipped Door (pixel-locked 50% clip-path -> slides purely left via translate3d) */}
      <div
        className="pointer-events-none absolute inset-0 flex items-center justify-center"
        style={{
          clipPath: "inset(0 50% 0 0)",
          background:
            "radial-gradient(circle at 50% 50%, rgba(34,211,238,0.16) 0%, transparent 45%), linear-gradient(135deg, #050f22 0%, #0a2542 58%, #0d3c5c 100%)",
          transform: doorsOpen ? "translate3d(-52vw, 0, 0)" : "translate3d(0, 0, 0)",
          transition: "transform 760ms cubic-bezier(0.77, 0, 0.175, 1)",
          willChange: "transform",
        }}
      >
        {lockup}
      </div>

      {/* Right Clipped Door (pixel-locked 50% clip-path -> slides purely right via translate3d) */}
      <div
        className="pointer-events-none absolute inset-0 flex items-center justify-center"
        style={{
          clipPath: "inset(0 0 0 50%)",
          background:
            "radial-gradient(circle at 50% 50%, rgba(99,102,241,0.16) 0%, transparent 45%), linear-gradient(225deg, #050f22 0%, #0a2542 58%, #0d3c5c 100%)",
          transform: doorsOpen ? "translate3d(52vw, 0, 0)" : "translate3d(0, 0, 0)",
          transition: "transform 760ms cubic-bezier(0.77, 0, 0.175, 1)",
          willChange: "transform",
        }}
      >
        {lockup}
      </div>

      {/* Center Energy Seam Flash */}
      <div
        className="pointer-events-none absolute inset-y-0 left-1/2 w-[3px] -translate-x-1/2 bg-gradient-to-b from-transparent via-cyan-300 to-transparent"
        style={{
          opacity: isCharging ? 0.95 : 0,
          transition: "opacity 240ms ease",
          willChange: "opacity",
        }}
      />
    </div>
  );
}
