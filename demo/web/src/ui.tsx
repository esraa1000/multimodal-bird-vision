import type { ReactNode } from 'react'
import { pct } from './api'

export function Step({ n, title, children, lead }: { n: number | string; title: string; lead?: ReactNode; children?: ReactNode }) {
  return (
    <section className="step">
      <div className="step-head">
        <span className="step-n">{n}</span>
        <div>
          <h3>{title}</h3>
          {lead && <p className="lead">{lead}</p>}
        </div>
      </div>
      {children && <div className="step-body">{children}</div>}
    </section>
  )
}

export function Figure({ src, caption, sub, size, pixelated }: { src: string; caption?: ReactNode; sub?: ReactNode; size?: number; pixelated?: boolean }) {
  return (
    <figure className="fig" style={size ? { width: size } : undefined}>
      {caption && <figcaption className="fig-title">{caption}</figcaption>}
      <img src={src} alt={typeof caption === 'string' ? caption : ''} className={pixelated ? 'pixelated' : undefined} />
      {sub && <div className="fig-sub">{sub}</div>}
    </figure>
  )
}

export function Bars({ items, highlight }: { items: { label: string; p: number }[]; highlight?: string }) {
  const max = Math.max(...items.map((i) => i.p), 1e-6)
  return (
    <div className="bars">
      {items.map((it) => (
        <div key={it.label} className={`bar-row${it.label === highlight ? ' hl' : ''}`}>
          <span className="bar-label" title={it.label}>{it.label}</span>
          <span className="bar-track">
            <span className="bar-fill" style={{ width: `${(it.p / max) * 100}%` }} />
          </span>
          <span className="bar-value">{pct(it.p)}</span>
        </div>
      ))}
    </div>
  )
}

export function Loading({ what }: { what: string }) {
  return (
    <div className="loading">
      <span className="spinner" /> {what}
    </div>
  )
}

export function ErrorBox({ error }: { error: string }) {
  return <div className="error">Could not load: {error}</div>
}

export function Chip({ children, tone }: { children: ReactNode; tone?: 'good' | 'bad' | 'muted' | 'accent' }) {
  return <span className={`chip ${tone ?? ''}`}>{children}</span>
}

export function Tabs<T extends string>({ value, options, onChange }: { value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void }) {
  return (
    <div className="seg">
      {options.map((o) => (
        <button key={o.value} className={o.value === value ? 'on' : ''} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="note">{children}</p>
}
