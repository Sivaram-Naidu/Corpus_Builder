import { useCallback, useEffect, useRef, useState, type DependencyList } from 'react'
import { errorMessage } from '../services/api'

interface ApiState<T> {
  data: T | undefined
  error: string | undefined
  loading: boolean
  reload: () => Promise<void>
}

/** Fetch data on mount / when deps change; `reload` refetches without flashing a spinner. */
export function useApi<T>(fetcher: () => Promise<T>, deps: DependencyList): ApiState<T> {
  const [data, setData] = useState<T>()
  const [error, setError] = useState<string>()
  const [loading, setLoading] = useState(true)
  const fetcherRef = useRef(fetcher)
  const requestId = useRef(0)

  useEffect(() => {
    fetcherRef.current = fetcher
  })

  const reload = useCallback(async () => {
    const id = ++requestId.current
    try {
      const result = await fetcherRef.current()
      if (id === requestId.current) {
        setData(result)
        setError(undefined)
      }
    } catch (err) {
      if (id === requestId.current) setError(errorMessage(err))
    } finally {
      if (id === requestId.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    setLoading(true)
    void reload()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  return { data, error, loading, reload }
}

/** Run `callback` every `intervalMs` while `enabled`. */
export function usePolling(callback: () => void | Promise<void>, intervalMs: number, enabled: boolean) {
  const saved = useRef(callback)
  useEffect(() => {
    saved.current = callback
  })
  useEffect(() => {
    if (!enabled) return
    const id = window.setInterval(() => void saved.current(), intervalMs)
    return () => window.clearInterval(id)
  }, [intervalMs, enabled])
}
