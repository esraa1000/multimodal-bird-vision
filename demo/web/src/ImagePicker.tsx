import { useEffect, useMemo, useState } from 'react'
import { STATIC, imageUrl, pretty, useApi, type ImageItem, type Json, type Sample } from './api'
import { ErrorBox, Loading, Tabs } from './ui'

const PAGE = 48

export default function ImagePicker({ meta, current, onPick, onClose }: { meta: Json; current: Sample; onPick: (s: Sample) => void; onClose: () => void }) {
  const [split, setSplit] = useState(current.split)
  const [species, setSpecies] = useState<number | ''>('')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)
  const [speciesFilter, setSpeciesFilter] = useState('')

  useEffect(() => setPage(0), [split, species, query])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const path = `/api/images?split=${STATIC ? 'all' : split}&offset=${page * PAGE}&limit=${PAGE}` +
    (species !== '' ? `&species=${species}` : '') + (query ? `&q=${encodeURIComponent(query)}` : '')
  const { data, loading, error } = useApi(path)
  const speciesList: { id: number; name: string }[] = STATIC
    ? meta.species.filter((s: { id: number }) => meta.items.some((i: ImageItem) => i.label === s.id))
    : meta.species
  const filtered = useMemo(
    () => speciesList.filter((s) => pretty(s.name).toLowerCase().includes(speciesFilter.toLowerCase())),
    [speciesList, speciesFilter],
  )
  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1

  const random = () => {
    if (STATIC) {
      const others = meta.items.filter((i: ImageItem) => i.split !== current.split || i.index !== current.index)
      const it = others[Math.floor(Math.random() * others.length)]
      onPick({ split: it.split, index: it.index })
      return
    }
    const n = meta.splits[split]
    onPick({ split, index: Math.floor(Math.random() * n) })
  }

  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Choose an image">
        <div className="modal-head">
          <h2>Choose a bird from the dataset</h2>
          <button className="icon-btn" onClick={onClose} aria-label="Close">✕</button>
        </div>
        <div className="picker-controls">
          {STATIC ? (
            <span className="small muted">{meta.items.length} preselected birds in the online version · run the app locally for all 11,788 images</span>
          ) : <Tabs
            value={split}
            onChange={setSplit}
            options={[
              { value: 'train', label: `Train (${meta.splits.train.toLocaleString()})` },
              { value: 'val', label: `Validation (${meta.splits.val.toLocaleString()})` },
              { value: 'test', label: `Test (${meta.splits.test.toLocaleString()})` },
            ]}
          />}
          <div className="species-select">
            <input placeholder="Filter species…" value={speciesFilter} onChange={(e) => setSpeciesFilter(e.target.value)} />
            <select value={species} onChange={(e) => setSpecies(e.target.value === '' ? '' : Number(e.target.value))}>
              <option value="">{STATIC ? 'All species' : 'All 200 species'}</option>
              {filtered.map((s) => (
                <option key={s.id} value={s.id}>{s.id + 1}. {pretty(s.name)}</option>
              ))}
            </select>
          </div>
          <input className="search" placeholder="Search file name…" value={query} onChange={(e) => setQuery(e.target.value)} />
          <button className="btn" onClick={random}>🎲 Random image</button>
        </div>
        <div className="picker-grid">
          {loading && <Loading what="Loading images…" />}
          {error && <ErrorBox error={error} />}
          {data?.items.map((it: ImageItem) => {
            const on = it.split === current.split && it.index === current.index
            return (
              <button key={`${it.split}-${it.index}`} className={`thumb${on ? ' on' : ''}`} onClick={() => onPick({ split: it.split, index: it.index })} title={it.file_name}>
                <img src={imageUrl(it, 180)} alt={it.species} loading="lazy" />
                <span>{pretty(it.species)}</span>
              </button>
            )
          })}
          {data && data.total === 0 && <p className="muted">No images match.</p>}
        </div>
        <div className="pager">
          <button className="btn ghost" disabled={page === 0} onClick={() => setPage(page - 1)}>← Previous</button>
          <span className="muted">Page {page + 1} of {pages}{data ? ` · ${data.total.toLocaleString()} images` : ''}</span>
          <button className="btn ghost" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next →</button>
        </div>
      </div>
    </div>
  )
}
