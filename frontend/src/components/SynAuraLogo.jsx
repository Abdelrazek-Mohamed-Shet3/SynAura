import { useId } from "react";

export default function SynAuraLogo({ className = "h-10 w-10" }) {
  const uid = useId().replace(/:/g, "");
  const bgId = `synaura-bg-${uid}`;
  const borderId = `synaura-border-${uid}`;
  const glowId = `synaura-glow-${uid}`;

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      fill="none"
      className={className}
      aria-label="SynAura Logo"
    >
      <defs>
        <linearGradient id={bgId} x1="4" y1="4" x2="60" y2="60" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#07142b" />
          <stop offset="55%" stopColor="#0d2645" />
          <stop offset="100%" stopColor="#113c5e" />
        </linearGradient>
        <linearGradient id={borderId} x1="8" y1="6" x2="56" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#67e8f9" stopOpacity="0.7" />
          <stop offset="50%" stopColor="#2dd4bf" stopOpacity="0.35" />
          <stop offset="100%" stopColor="#818cf8" stopOpacity="0.7" />
        </linearGradient>
        <radialGradient id={glowId} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#07142b" stopOpacity="0" />
        </radialGradient>
      </defs>

      <rect x="2" y="2" width="60" height="60" rx="16" fill={`url(#${bgId})`} />
      <rect
        x="2.75"
        y="2.75"
        width="58.5"
        height="58.5"
        rx="15.25"
        stroke={`url(#${borderId})`}
        strokeWidth="1.5"
      />
      <circle cx="32" cy="32" r="23" fill={`url(#${glowId})`} />

      {/* Top Tri-Modal Ribbons (Audio -> Text -> Vision) */}
      <path d="M18 37 C11 23 22 13 37 10" stroke="#38bdf8" strokeWidth="3.2" strokeLinecap="round" />
      <path d="M22 33 C18 22 29 17 42 13.5" stroke="#2dd4bf" strokeWidth="2.9" strokeLinecap="round" />
      <path d="M26 29.5 C26 22 35 19.5 46 17.5" stroke="#818cf8" strokeWidth="2.6" strokeLinecap="round" />

      {/* Bottom Mirror Tri-Modal Ribbons */}
      <path d="M46 27 C53 41 42 51 27 54" stroke="#38bdf8" strokeWidth="3.2" strokeLinecap="round" />
      <path d="M42 31 C46 42 35 47 22 50.5" stroke="#2dd4bf" strokeWidth="2.9" strokeLinecap="round" />
      <path d="M38 34.5 C38 42 29 44.5 18 46.5" stroke="#818cf8" strokeWidth="2.6" strokeLinecap="round" />

      {/* Inner Acoustic Soundwave Bars */}
      <line x1="20.5" y1="29.5" x2="20.5" y2="34.5" stroke="#67e8f9" strokeWidth="2" strokeLinecap="round" />
      <line x1="23.8" y1="27.5" x2="23.8" y2="36.5" stroke="#22d3ee" strokeWidth="2" strokeLinecap="round" />
      <line x1="40.2" y1="27.5" x2="40.2" y2="36.5" stroke="#818cf8" strokeWidth="2" strokeLinecap="round" />
      <line x1="43.5" y1="29.5" x2="43.5" y2="34.5" stroke="#a5b4fc" strokeWidth="2" strokeLinecap="round" />

      {/* Central Cognitive Iris Core */}
      <circle cx="32" cy="32" r="5.5" fill="#07142b" stroke="#67e8f9" strokeWidth="1.8" />
      <circle cx="32" cy="32" r="2.7" fill="#38bdf8" />
    </svg>
  );
}
