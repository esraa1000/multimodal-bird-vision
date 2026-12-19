/** Pipeline progress as an egg: it wobbles while working, cracks as steps finish, and hatches at 100 %. */

const EGG = 'M60 10 C30 10 14 60 14 88 C14 118 35 132 60 132 C85 132 106 118 106 88 C106 60 90 10 60 10Z'
const ZIG = '10,72 25,62 40,74 55,62 70,74 85,62 100,74 110,66'
const CRACKS = [
  'M60 40 L54 50 L62 56 L56 66',
  'M34 58 L42 64 L38 72',
  'M86 56 L78 64 L84 72 L80 80',
]

export default function Egg({ progress, label, size = 120, compact = false }: { progress: number; label?: string; size?: number; compact?: boolean }) {
  const p = Math.max(0, Math.min(1, progress))
  const hatched = p >= 1
  const shown = hatched ? CRACKS.length : Math.floor(p * CRACKS.length + 0.001)
  return (
    <div className={`egg${hatched ? ' hatched' : ''}${compact ? ' compact' : ''}`} role="progressbar" aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Math.round(p * 100)} aria-label={label ?? 'progress'}>
      <svg viewBox="0 0 120 140" width={size} height={(size * 140) / 120} aria-hidden>
        <defs>
          <clipPath id="egg-top"><polygon points={`${ZIG} 120,66 120,0 0,0 0,72`} /></clipPath>
          <clipPath id="egg-bottom"><polygon points={`${ZIG} 120,66 120,140 0,140 0,72`} /></clipPath>
        </defs>
        <ellipse cx="60" cy="136" rx="34" ry="4" className="egg-shadow" />
        <g className="egg-body">
          {/* the chick sits inside, behind the lower shell */}
          <g className="chick">
            <circle cx="60" cy="74" r="25" className="chick-head" />
            <path d="M40 80 q-12 -6 -14 6 q8 2 14 -2z" className="chick-wing" />
            <path d="M80 80 q12 -6 14 6 q-8 2 -14 -2z" className="chick-wing" />
            <circle cx="51" cy="68" r="3.2" className="chick-eye" />
            <circle cx="69" cy="68" r="3.2" className="chick-eye" />
            <circle cx="52" cy="67" r="1" fill="#fff" />
            <circle cx="70" cy="67" r="1" fill="#fff" />
            <path d="M55 76 L65 76 L60 83 Z" className="chick-beak" />
            <ellipse cx="45" cy="78" rx="4" ry="2.5" className="chick-cheek" />
            <ellipse cx="75" cy="78" rx="4" ry="2.5" className="chick-cheek" />
          </g>
          <path d={EGG} clipPath="url(#egg-bottom)" className="shell" />
          <g className="shell-top">
            <path d={EGG} clipPath="url(#egg-top)" className="shell" />
            {CRACKS.slice(0, shown).map((d, i) => <path key={i} d={d} className="crack" />)}
          </g>
          {hatched && <polyline points={ZIG} className="crack-line" />}
        </g>
      </svg>
      {!compact && <div className="egg-bar"><span style={{ width: `${p * 100}%` }} /></div>}
      {!compact && <span className="egg-label">{hatched ? 'Hatched! Pipeline complete' : label ?? `${Math.round(p * 100)} %`}</span>}
    </div>
  )
}
