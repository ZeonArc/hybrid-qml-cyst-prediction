import { useCallback, useEffect, useRef, useState } from 'react'
import { getHealth, getModelInfo, getScanTypes } from '@/services/predictionApi'
import type { BackendStatus, HealthResponse, ModelInfo, ScanTypeStatus } from '@/types/prediction'

interface BackendState {
  status: BackendStatus
  health: HealthResponse | null
  info: ModelInfo | null
  scanTypes: ScanTypeStatus[]
  refresh: () => void
}

/**
 * Polls GET /health and GET /api/v1/scan-types so the UI can tell "backend unreachable" from
 * "backend up but no trained model for this scan type". Model details are (re)loaded whenever the
 * selected scan type changes or its model becomes ready.
 */
export function useBackendStatus(scanType: string | null, intervalMs = 10_000): BackendState {
  const [status, setStatus] = useState<BackendStatus>('checking')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [info, setInfo] = useState<ModelInfo | null>(null)
  const [scanTypes, setScanTypes] = useState<ScanTypeStatus[]>([])
  const [tick, setTick] = useState(0)
  /** `${scanType}:${model_ready}` for which `info` was last loaded (null = never / backend was offline). */
  const infoFor = useRef<string | null>(null)

  const refresh = useCallback(() => setTick((t) => t + 1), [])

  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false
    infoFor.current = null
    setInfo(null)

    async function check() {
      try {
        const h = await getHealth(controller.signal)
        if (cancelled) return
        setHealth(h)
        let types: ScanTypeStatus[] = []
        try {
          types = await getScanTypes(controller.signal)
          if (!cancelled) setScanTypes(types)
        } catch {
          /* older backend without scan types: fall back to the default model */
        }
        if (cancelled) return
        const selected = types.find((t) => t.key === scanType) ?? types.find((t) => t.is_default)
        const ready = selected ? selected.model_ready : h.model_ready
        setStatus(ready ? 'ready' : 'no-model')
        const key = `${selected?.key ?? ''}:${ready}`
        if (infoFor.current !== key) {
          try {
            const i = await getModelInfo(selected?.key, controller.signal)
            if (!cancelled) {
              setInfo(i)
              infoFor.current = key
            }
          } catch {
            /* info is optional; health already tells us the essentials */
          }
        }
      } catch {
        if (cancelled) return
        setHealth(null)
        setStatus('offline')
        infoFor.current = null
      }
    }

    void check()
    const timer = setInterval(() => void check(), intervalMs)
    return () => {
      cancelled = true
      controller.abort()
      clearInterval(timer)
    }
  }, [intervalMs, tick, scanType])

  return { status, health, info, scanTypes, refresh }
}
