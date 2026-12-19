import { useCallback, useEffect, useState } from 'react'
import { STATIC, fileTitle, imageUrl, pretty, useApi, type ImageItem, type Sample } from './api'
import ImagePicker from './ImagePicker'
import Egg from './Egg'
import { ErrorBox, Loading } from './ui'
import Overview from './pages/Overview'
import DataPage from './pages/DataPage'
import Classification from './pages/Classification'
import Colorization from './pages/Colorization'
import Captioning from './pages/Captioning'
import Results from './pages/Results'

const PAGES = [
  { id: 'overview', label: 'Pipeline', milestone: '' },
  { id: 'data', label: 'Data', milestone: 'M1' },
  { id: 'classification', label: 'Classification', milestone: 'M1' },
  { id: 'colorization', label: 'Colorization', milestone: 'M2' },
  { id: 'captioning', label: 'Captioning', milestone: 'M2' },
  { id: 'results', label: 'Results', milestone: '' },
] as const
type PageId = (typeof PAGES)[number]['id']

function readHash(): { page: PageId; sample: Sample } {
  const [p, q] = window.location.hash.replace(/^#\/?/, '').split('?')
  const params = new URLSearchParams(q ?? '')
  const page = (PAGES.find((x) => x.id === p)?.id ?? 'overview') as PageId
  const split = params.get('split') ?? 'test'
  const index = Number(params.get('i') ?? 0)
  return { page, sample: { split: ['train', 'val', 'test'].includes(split) ? split : 'test', index: Number.isFinite(index) ? index : 0 } }
}

export default function App() {
  const [{ page, sample }, setState] = useState(readHash)
  const [picking, setPicking] = useState(false)
  const meta = useApi('/api/meta')
  const info = useApi(`/api/sample/${sample.split}/${sample.index}`)

  useEffect(() => {
    const onHash = () => setState(readHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const go = useCallback((p: PageId, s: Sample = sample) => {
    window.location.hash = `/${p}?split=${s.split}&i=${s.index}`
  }, [sample])

  const pick = (s: Sample) => {
    setPicking(false)
    go(page, s)
  }

  const stage = Math.max(0, PAGES.findIndex((p) => p.id === page))

  const randomize = () => {
    if (!meta.data) return
    if (STATIC) {
      const others = meta.data.items.filter((i: ImageItem) => i.split !== sample.split || i.index !== sample.index)
      const it = others[Math.floor(Math.random() * others.length)]
      go(page, { split: it.split, index: it.index })
      return
    }
    const n = meta.data.splits[sample.split]
    go(page, { split: sample.split, index: Math.floor(Math.random() * n) })
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden>🐦</span>
          <div>
            <strong>Multimodal Bird Vision</strong>
            <span className="muted small">CUB-200-2011 · classification → colorization → captioning</span>
          </div>
        </div>
        <nav className="nav">
          {PAGES.map((p) => (
            <button key={p.id} className={p.id === page ? 'on' : ''} onClick={() => go(p.id)}>
              {p.label}
              {p.milestone && <span className="ms">{p.milestone}</span>}
            </button>
          ))}
        </nav>
        <div className="journey" aria-label="Pipeline progress">
          <div className="journey-track">
            <span className="journey-fill" style={{ width: `${(stage / (PAGES.length - 1)) * 100}%` }} />
            {PAGES.map((p, i) => (
              <button key={p.id} className={`journey-stop${i <= stage ? ' done' : ''}${i === stage ? ' here' : ''}`}
                style={{ left: `${(i / (PAGES.length - 1)) * 100}%` }} onClick={() => go(p.id)} title={p.label}>
                <span className="journey-dot" />
                <span className="journey-label">{p.label}</span>
              </button>
            ))}
            <div className="journey-egg" style={{ left: `${(stage / (PAGES.length - 1)) * 100}%` }}>
              <Egg key={page} progress={stage / (PAGES.length - 1)} compact size={46} label="Pipeline progress" />
            </div>
          </div>
        </div>
      </header>

      {page !== 'results' && (
        <div className="current">
          <img src={imageUrl(sample, 160)} alt="" className="current-img" />
          <div className="current-text">
            <span className="eyebrow">Selected image · {sample.split} split · #{sample.index + 1}</span>
            {info.data ? (
              <>
                <h1>{pretty(info.data.species)}</h1>
                <span className="muted small">{fileTitle(info.data.file_name)} · class {info.data.label + 1} of 200
                  {info.data.grayscale_original && ' · originally a black-and-white photo'}</span>
              </>
            ) : info.error ? <ErrorBox error={info.error} /> : <h1 className="muted">Loading…</h1>}
          </div>
          <div className="current-actions">
            <button className="btn" onClick={() => setPicking(true)} disabled={!meta.data}>Choose image</button>
            <button className="btn ghost" onClick={randomize} disabled={!meta.data}>🎲 Random</button>
          </div>
        </div>
      )}

      <main className="main">
        {meta.loading && <Loading what="Loading the dataset and model list (the first start takes a few seconds)…" />}
        {meta.error && <ErrorBox error={meta.error} />}
        {meta.data && (
          <>
            {page === 'overview' && <Overview sample={sample} go={(p) => go(p as PageId)} />}
            {page === 'data' && <DataPage sample={sample} info={info.data} meta={meta.data} />}
            {page === 'classification' && <Classification sample={sample} />}
            {page === 'colorization' && <Colorization sample={sample} />}
            {page === 'captioning' && <Captioning sample={sample} models={meta.data.models.captioning} />}
            {page === 'results' && <Results />}
          </>
        )}
      </main>

      {picking && meta.data && <ImagePicker meta={meta.data} current={sample} onPick={pick} onClose={() => setPicking(false)} />}
      <footer className="footer muted small">CSE488 Deep Learning · Ain Shams University · every result on the task pages is computed live by the project's own models and code.</footer>
    </div>
  )
}
