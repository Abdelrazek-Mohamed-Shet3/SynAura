import { useEffect, useState } from "react";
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
      {/* Subtle top-left glass specular highlight */}
      <path
        fill="#ffffff"
        fillOpacity="0.34"
        d="M9.6 6.2c-2.3 0-4.1 1.7-4.4 4.0-.1.5.5.8.8.4.8-1.1 2.0-1.9 3.6-2.1 1.1-.1 1.9-.6 2.1-1.3.2-.6-.5-1.0-2.1-1.0z"
      />
    </svg>
  );
}

const AMBIENT_HEARTS = [
  { left: "18%", top: "28%", size: "h-4 w-4", ax: "-8px", ay: "-16px", dur: "3.1s", delay: "0.1s" },
  { left: "82%", top: "26%", size: "h-5 w-5", ax: "10px", ay: "-18px", dur: "3.5s", delay: "0.4s" },
  { left: "14%", top: "70%", size: "h-3.5 w-3.5", ax: "7px", ay: "-14px", dur: "2.9s", delay: "0.7s" },
  { left: "85%", top: "68%", size: "h-4 w-4", ax: "-9px", ay: "-15px", dur: "3.3s", delay: "0.2s" },
];

const EXIT_HEARTS = [
  { x: "-170px", y: "-210px", r: "-24deg", size: "h-7 w-7", dur: "1.30s", delay: "0.00s", left: "44%", top: "54%" },
  { x: "165px", y: "-220px", r: "26deg", size: "h-8 w-8", dur: "1.35s", delay: "0.04s", left: "55%", top: "52%" },
  { x: "-65px", y: "-250px", r: "-14deg", size: "h-6 w-6", dur: "1.22s", delay: "0.08s", left: "48%", top: "48%" },
  { x: "70px", y: "-240px", r: "16deg", size: "h-7 w-7", dur: "1.26s", delay: "0.10s", left: "52%", top: "47%" },
  { x: "-220px", y: "-165px", r: "-30deg", size: "h-5 w-5", dur: "1.36s", delay: "0.12s", left: "38%", top: "55%" },
  { x: "225px", y: "-175px", r: "28deg", size: "h-6 w-6", dur: "1.32s", delay: "0.14s", left: "62%", top: "55%" },
  { x: "-110px", y: "-280px", r: "-18deg", size: "h-5 w-5", dur: "1.42s", delay: "0.16s", left: "45%", top: "45%" },
  { x: "115px", y: "-275px", r: "19deg", size: "h-5 w-5", dur: "1.40s", delay: "0.18s", left: "55%", top: "44%" },
  { x: "-15px", y: "-265px", r: "8deg", size: "h-9 w-9", dur: "1.38s", delay: "0.03s", left: "50%", top: "50%" },
  { x: "-180px", y: "-235px", r: "-22deg", size: "h-4 w-4", dur: "1.28s", delay: "0.20s", left: "42%", top: "49%" },
  { x: "185px", y: "-225px", r: "22deg", size: "h-4 w-4", dur: "1.26s", delay: "0.22s", left: "58%", top: "50%" },
  { x: "20px", y: "-210px", r: "-10deg", size: "h-6 w-6", dur: "1.24s", delay: "0.14s", left: "51%", top: "56%" },
  { x: "-130px", y: "-175px", r: "-15deg", size: "h-6 w-6", dur: "1.32s", delay: "0.11s", left: "35%", top: "51%" },
  { x: "135px", y: "-180px", r: "16deg", size: "h-6 w-6", dur: "1.34s", delay: "0.09s", left: "65%", top: "51%" },
  { x: "-260px", y: "-190px", r: "-28deg", size: "h-5 w-5", dur: "1.38s", delay: "0.15s", left: "40%", top: "48%" },
  { x: "260px", y: "-195px", r: "26deg", size: "h-5 w-5", dur: "1.38s", delay: "0.17s", left: "60%", top: "48%" },
];

/**
 * Creative Split-Curtain & Editorial Glass Supervision Sequence:
 * 1) Enter & Charge (0–720ms): SynAura emblem glows & charges down the center seam.
 * 2) Curtain Split (720–1450ms): Left/Right doors + logo halves sweep outward.
 * 3) Creative Supervision Showcase (~4s: 1100–5150ms): Blurred atmospheric backdrop with
 *    iridescent floating crest, orbiting arcs, and "Supervised by Eng. Wafaa Mohamed ❤️".
 * 4) Blooming Hearts Exit (5150–6350ms): Glass veil clears while crimson hearts float away.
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
    const t3 = setTimeout(() => setPhase("dedication"), 1120);
    const t4 = setTimeout(() => setPhase("heartsExit"), 5150);
    const t5 = setTimeout(() => onDone?.(), 6350);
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
          setTimeout(() => onDone?.(), 1100);
        }
      }}
      className={`fixed inset-0 z-50 overflow-hidden select-none ${
        isExiting ? "pointer-events-none" : "cursor-pointer"
      }`}
      aria-hidden="true"
    >
      {/* Dimmed Atmospheric Blurred Veil Over Studio */}
      <div
        className={`absolute inset-0 transition-all duration-700 ${
          isExiting
            ? "bg-[#040c1a]/0 backdrop-blur-0"
            : "bg-[#040c1a]/62 backdrop-blur-lg"
        }`}
      />

      {/* Creative Aurora Glass Supervision Showcase (100% English Editorial Design) */}
      <div
        className={`absolute inset-0 flex items-center justify-center px-5 transition-all duration-700 ${
          showDedication
            ? "scale-100 opacity-100"
            : isExiting
              ? "scale-105 opacity-0"
              : "scale-92 opacity-0"
        }`}
      >
        <div className="relative w-full max-w-[600px]">
          {/* Dual Warm Crimson & Ocean Cyan Ambient Halos */}
          <div className="pointer-events-none absolute -left-10 -top-10 h-44 w-44 rounded-full bg-cyan-400/20 blur-3xl" />
          <div className="pointer-events-none absolute -bottom-10 -right-10 h-48 w-48 rounded-full bg-rose-500/22 blur-3xl" />

          {/* Ambient gently drifting mini-hearts during the 4s display */}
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
                }}
              >
                <GlossyHeartSvg
                  className={`${ah.size} drop-shadow-[0_0_10px_rgba(244,63,94,0.65)]`}
                  idPrefix={`amb-${idx}`}
                />
              </div>
            ))}

          {/* Iridescent Silk-Glass Rim */}
          <div className="relative rounded-[40px] bg-gradient-to-br from-cyan-300/45 via-rose-300/35 to-indigo-400/45 p-[1.5px] shadow-[0_30px_90px_rgba(2,10,24,0.65)]">
            <div className="relative overflow-hidden rounded-[38.5px] bg-gradient-to-b from-white/[0.11] via-[#0a213b]/70 to-[#071429]/82 px-8 pb-8 pt-12 text-center backdrop-blur-2xl sm:px-14 sm:pb-10 sm:pt-14">
              {/* Top specular light sweep */}
              <div className="pointer-events-none absolute inset-x-10 top-0 h-[1px] bg-gradient-to-r from-transparent via-white/60 to-transparent" />

              {/* Decorative curved acoustic/aura SVG arcs */}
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

              {/* Eyebrow with flanking editorial hairlines */}
              <div className="mb-3 flex items-center justify-center gap-3">
                <span className="h-[1px] w-10 bg-gradient-to-r from-transparent to-rose-300/70 sm:w-14" />
                <span className="text-[11px] font-semibold uppercase tracking-[0.34em] text-rose-200/90">
                  Supervised By
                </span>
                <span className="h-[1px] w-10 bg-gradient-to-l from-transparent to-cyan-300/70 sm:w-14" />
              </div>

              {/* Hero Supervisor Name + Glossy Beating Crimson Heart */}
              <div className="flex flex-wrap items-center justify-center gap-3.5">
                <h2 className="bg-gradient-to-r from-white via-rose-50 to-cyan-100 bg-clip-text text-3xl font-extrabold tracking-tight text-transparent drop-shadow-[0_4px_18px_rgba(255,255,255,0.16)] sm:text-[42px] sm:leading-tight">
                  Eng. Wafaa Mohamed
                </h2>
                <span className="relative inline-flex items-center justify-center">
                  <span className="absolute -inset-3 rounded-full bg-rose-500/35 blur-lg" />
                  <GlossyHeartSvg
                    className="animate-synaura-heartbeat relative h-9 w-9 drop-shadow-[0_6px_18px_rgba(244,63,94,0.85)] sm:h-11 sm:w-11"
                    idPrefix="hero"
                  />
                </span>
              </div>

              {/* Warm Serif Editorial Description */}
              <p
                className="mx-auto mt-3 max-w-md text-sm italic leading-relaxed text-sky-100/80 sm:text-[15px]"
                style={{ fontFamily: 'Georgia, "Times New Roman", serif' }}
              >
                Guided with inspiring mentorship, care, and creative vision — powering SynAura&apos;s journey.
              </p>

              {/* Subtle Signature Footer */}
              <div className="mt-5 flex items-center justify-center gap-2 text-[10px] font-semibold uppercase tracking-[0.26em] text-cyan-200/65">
                <span>SynAura Studio</span>
                <span className="h-1 w-1 rounded-full bg-rose-400" />
                <span>Cognitive Affective AI</span>
              </div>

              {/* Sleek 4s Liquid Aura Progress Hairline */}
              <div className="mx-auto mt-5 h-[2px] w-44 overflow-hidden rounded-full bg-white/10">
                {showDedication && (
                  <div className="animate-synaura-progress h-full w-full bg-gradient-to-r from-cyan-300 via-rose-400 to-indigo-400" />
                )}
              </div>
            </div>
          </div>

          {/* Floating SynAura Medallion Crest Breaking the Top Rim */}
          <div className="pointer-events-none absolute -top-7 left-1/2 -translate-x-1/2">
            <div className="rounded-2xl bg-gradient-to-br from-cyan-300/60 via-white/40 to-rose-400/60 p-[1.5px] shadow-[0_10px_30px_rgba(34,211,238,0.4)]">
              <div className="rounded-[15px] bg-[#07142b] p-1.5">
                <SynAuraLogo className="h-11 w-11" />
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Blooming Crimson Hearts Shower on Exit */}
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
              <GlossyHeartSvg
                className={`${h.size} drop-shadow-[0_6px_16px_rgba(244,63,94,0.65)]`}
                idPrefix={`exit-${i}`}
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
