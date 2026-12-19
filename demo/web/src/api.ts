import { useEffect, useState } from 'react'

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Json = any

export type Sample = { split: string; index: number }

export type ImageItem = {
  split: string
  index: number
  file_name: string
  label: number
  species: string
}

/** Built with VITE_STATIC=1: read precomputed files (demo/export_static.py) instead of the API. */
export const STATIC = import.meta.env.VITE_STATIC === '1'
const DATA = `${import.meta.env.BASE_URL}static-data/`

export const imageUrl = (s: Sample, size?: number) =>
  STATIC
    ? `${DATA}img/${s.split}_${s.index}${size && size <= 200 ? '_thumb' : ''}.jpg`
    : `/api/image/${s.split}/${s.index}${size ? `?size=${size}` : ''}`

async function fetchJson(url: string, missing: string): Promise<Json> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(res.status === 404 ? missing : `${res.status}: ${res.statusText}`)
  return res.json()
}

/** Map an API path to the precomputed file that holds the same JSON. */
async function staticJson(path: string): Promise<Json> {
  const url = new URL(path, 'http://static')
  const [, route, split, index] = url.pathname.split('/').filter(Boolean)
  const q = url.searchParams
  const missing = 'Not included in the online version. Run the app locally to use any image.'
  if (route === 'meta' || route === 'results') return fetchJson(`${DATA}${route}.json`, missing)
  if (route === 'images') {
    const meta = await fetchJson(`${DATA}meta.json`, missing)
    let items: ImageItem[] = meta.items
    const species = q.get('species')
    if (species) items = items.filter((i) => i.label === Number(species))
    const query = (q.get('q') ?? '').toLowerCase().replace(/ /g, '_')
    if (query) items = items.filter((i) => i.file_name.toLowerCase().includes(query))
    const offset = Number(q.get('offset') ?? 0)
    return { total: items.length, items: items.slice(offset, offset + Number(q.get('limit') ?? 48)) }
  }
  const key = `${split}_${index}`
  if (route === 'caption') return fetchJson(`${DATA}caption/${key}_${q.get('model') ?? 'effnet_lstm_attention'}.json`, missing)
  return fetchJson(`${DATA}${route}/${key}.json`, missing)
}

export async function getJson(path: string): Promise<Json> {
  if (STATIC) return staticJson(path)
  const res = await fetch(path)
  if (!res.ok) {
    let detail = res.statusText
    try {
      detail = (await res.json()).detail ?? detail
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json()
}

/** Fetch JSON whenever `path` changes; `null` path = do nothing. */
export function useApi(path: string | null) {
  const [state, setState] = useState<{ data: Json; error: string | null; loading: boolean }>({
    data: null,
    error: null,
    loading: false,
  })
  useEffect(() => {
    if (!path) return
    let alive = true
    setState({ data: null, error: null, loading: true })
    getJson(path)
      .then((data) => alive && setState({ data, error: null, loading: false }))
      .catch((e: Error) => alive && setState({ data: null, error: e.message, loading: false }))
    return () => {
      alive = false
    }
  }, [path])
  return state
}

export const pct = (p: number, digits = 1) => `${(p * 100).toFixed(digits)}%`
export const pretty = (name: string) => name.replace(/_/g, ' ')
export const fileTitle = (fileName: string) => fileName.replace(/\.jpg$/i, '').replace(/_/g, ' ')
