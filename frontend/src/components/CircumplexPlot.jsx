/**
 * Russell's 2D Valence–Arousal Circumplex Model of Affect.
 * Valence: [-1, +1] (horizontal), Arousal: [0, 1] mapped to [-1, +1] (vertical).
 */
export default function CircumplexPlot({ valence = 0, arousal = 0.5, emotion = "neutral", accentHex = "#0ea5e9" }) {
  const cx = 110 + Math.max(-1, Math.min(1, valence)) * 84;
  // arousal 0 -> bottom (194), arousal 1 -> top (26)
  const cy = 194 - Math.max(0, Math.min(1, arousal)) * 168;

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 220 220" className="h-[190px] w-[190px] overflow-visible">
        <defs>
          <radialGradient id="circumplexGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={accentHex} stopOpacity="0.45" />
            <stop offset="100%" stopColor={accentHex} stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Outer circle & quadrant rings */}
        <circle cx="110" cy="110" r="88" fill="rgba(255,255,255,0.55)" stroke="rgba(148,163,184,0.4)" strokeWidth="1.2" />
        <circle cx="110" cy="110" r="46" fill="none" stroke="rgba(148,163,184,0.28)" strokeDasharray="3 3" />

        {/* Axes */}
        <line x1="22" y1="110" x2="198" y2="110" stroke="rgba(100,116,139,0.4)" strokeWidth="1" />
        <line x1="110" y1="22" x2="110" y2="198" stroke="rgba(100,116,139,0.4)" strokeWidth="1" />

        {/* Quadrant labels */}
        <text x="110" y="14" textAnchor="middle" className="fill-slate-600 text-[9px] font-semibold">
          HIGH AROUSAL
        </text>
        <text x="110" y="214" textAnchor="middle" className="fill-slate-600 text-[9px] font-semibold">
          CALM / LOW AROUSAL
        </text>
        <text x="14" y="106" textAnchor="start" className="fill-rose-600 text-[8.5px] font-semibold">
          -VAL
        </text>
        <text x="206" y="106" textAnchor="end" className="fill-emerald-700 text-[8.5px] font-semibold">
          +VAL
        </text>

        <text x="58" y="64" textAnchor="middle" className="fill-slate-400 text-[8px]">Tense / Angry</text>
        <text x="162" y="64" textAnchor="middle" className="fill-slate-400 text-[8px]">Excited / Happy</text>
        <text x="58" y="162" textAnchor="middle" className="fill-slate-400 text-[8px]">Fatigued / Sad</text>
        <text x="162" y="162" textAnchor="middle" className="fill-slate-400 text-[8px]">Calm / Focused</text>

        {/* Crosshair to current point */}
        <line x1="110" y1="110" x2={cx} y2={cy} stroke={accentHex} strokeWidth="1.5" strokeDasharray="3 2" opacity="0.65" />

        {/* Point glow + marker */}
        <circle cx={cx} cy={cy} r="18" fill="url(#circumplexGlow)" />
        <circle cx={cx} cy={cy} r="6.5" fill={accentHex} stroke="#ffffff" strokeWidth="2" />
        <text
          x={cx}
          y={cy - 11}
          textAnchor="middle"
          className="fill-slate-900 text-[9.5px] font-bold capitalize"
        >
          {emotion}
        </text>
      </svg>
    </div>
  );
}
