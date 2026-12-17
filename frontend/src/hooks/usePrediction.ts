import { useCallback, useEffect, useRef, useState } from 'react'
import { predict } from '@/services/predictionApi'
import { ApiError, type PredictionResponse } from '@/types/prediction'

export type PredictionState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'success'; result: PredictionResponse }
  | { status: 'error'; error: ApiError }

/** Request lifecycle for POST /api/v1/predict with duplicate-submission and unmount protection. */
export function usePrediction() {
  const [state, setState] = useState<PredictionState>({ status: 'idle' })
  const inFlight = useRef(false)
  const controller = useRef<AbortController | null>(null)

  useEffect(() => () => controller.current?.abort(), [])

  const run = useCallback(async (file: File, scanType?: string): Promise<PredictionResponse | null> => {
    if (inFlight.current) return null // ignore double clicks / Enter-key repeats
    inFlight.current = true
    controller.current = new AbortController()
    setState({ status: 'loading' })
    try {
      const result = await predict(file, { scanType, signal: controller.current.signal })
      setState({ status: 'success', result })
      return result
    } catch (err) {
      if (err instanceof ApiError && err.kind === 'aborted') {
        setState({ status: 'idle' })
      } else {
        setState({
          status: 'error',
          error: err instanceof ApiError ? err : new ApiError('network', 'Unexpected error while predicting.'),
        })
      }
    } finally {
      inFlight.current = false
    }
    return null
  }, [])

  const reset = useCallback(() => {
    controller.current?.abort()
    inFlight.current = false
    setState({ status: 'idle' })
  }, [])

  return { state, run, reset }
}
