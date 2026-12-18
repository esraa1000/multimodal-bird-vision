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

export const imageUrl = (s: Sample, size?: number) =>
  `/api/image/${s.split}/${s.index}${size ? `?size=${size}` : ''}`

export async function getJson(path: string): Promise<Json> {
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
