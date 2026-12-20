import { useEffect, useState } from "react";
import SynAuraLogo from "./SynAuraLogo";

/**
 * Full-screen split-curtain intro animation:
 * 1) Renders the glowing SynAura emblem whole in the center.
 * 2) Fires a brief luminous vertical energy seam down the exact center.
 * 3) Splits both the backdrop and the SynAura logo cleanly in half —
 *    left half glides left (-105%), right half glides right (+105%) — unveiling the Studio.
 */
export default function IntroSplash({ onDone }) {
  const [phase, setPhase] = useState("enter"); // "enter" -> "charge" -> "split"

  useEffect(() => {
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      onDone?.();
      return undefined;
    }

    const t1 = setTimeout(() => setPhase("charge"), 480);
    const t2 = setTimeout(() => setPhase("split"), 780);
    const t3 = setTimeout(() => onDone?.(), 1650);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(t3);
    };
  }, [onDone]);

  const isSplitting = phase === "split";
  const isCharging = phase === "charge";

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
        if (!isSplitting) setPhase("split");
      }}
      className={`fixed inset-0 z-50 overflow-hidden select-none ${
        isSplitting ? "pointer-events-none" : "cursor-pointer"
      }`}
      aria-hidden="true"
    >
      {/* Left Half Door + Left Half of Centered Logo */}
      <div
        className="absolute inset-y-0 left-0 w-1/2 overflow-hidden"
        style={{
          background:
            "radial-gradient(circle at 100% 50%, rgba(34,211,238,0.22) 0%, transparent 55%), linear-gradient(135deg, #050f22 0%, #0a2542 58%, #0d3c5c 100%)",
          transform: isSplitting ? "translate3d(-104%, 0, 0)" : "translate3d(0, 0, 0)",
          transition: "transform 820ms cubic-bezier(0.77, 0, 0.175, 1)",
          willChange: "transform",
        }}
      >
        <div
          className="absolute top-1/2"
          style={{ left: "100%", transform: "translate(-50%, -50%)" }}
        >
          {lockupContent}
        </div>
        {/* Seam highlight on inner split edge */}
        <div
          className={`absolute inset-y-0 right-0 w-[2px] bg-gradient-to-b from-transparent via-cyan-300 to-transparent transition-opacity duration-300 ${
            isCharging || isSplitting ? "opacity-90" : "opacity-0"
          }`}
        />
      </div>

      {/* Right Half Door + Right Half of Centered Logo */}
      <div
        className="absolute inset-y-0 right-0 w-1/2 overflow-hidden"
        style={{
          background:
            "radial-gradient(circle at 0% 50%, rgba(99,102,241,0.22) 0%, transparent 55%), linear-gradient(225deg, #050f22 0%, #0a2542 58%, #0d3c5c 100%)",
          transform: isSplitting ? "translate3d(104%, 0, 0)" : "translate3d(0, 0, 0)",
          transition: "transform 820ms cubic-bezier(0.77, 0, 0.175, 1)",
          willChange: "transform",
        }}
      >
        <div
          className="absolute top-1/2"
          style={{ left: "0%", transform: "translate(-50%, -50%)" }}
        >
          {lockupContent}
        </div>
        {/* Seam highlight on inner split edge */}
        <div
          className={`absolute inset-y-0 left-0 w-[2px] bg-gradient-to-b from-transparent via-indigo-300 to-transparent transition-opacity duration-300 ${
            isCharging || isSplitting ? "opacity-90" : "opacity-0"
          }`}
        />
      </div>

      {/* Brief Central Laser Seam Flash just as the logo divides */}
      <div
        className={`pointer-events-none absolute inset-y-0 left-1/2 w-[3px] -translate-x-1/2 bg-gradient-to-b from-transparent via-cyan-300 to-transparent blur-[1px] transition-all duration-300 ${
          isCharging ? "scale-y-100 opacity-95" : "scale-y-50 opacity-0"
        }`}
      />
    </div>
  );
}
