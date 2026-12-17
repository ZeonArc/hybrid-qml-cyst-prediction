import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { toast } from 'sonner'
import { GradCAMViewer } from '@/components/explainability/GradCAMViewer'
import { DashboardLayout } from '@/components/layout/DashboardLayout'
import { Header } from '@/components/layout/Header'
import { InferenceMetrics } from '@/components/prediction/InferenceMetrics'
import { PredictionPanel } from '@/components/prediction/PredictionPanel'
import { QuantumTelemetry } from '@/components/quantum/QuantumTelemetry'
import { ImageUpload } from '@/components/upload/ImageUpload'
import { ScanTypePicker } from '@/components/upload/ScanTypePicker'
import { SessionHistory, type HistoryEntry } from '@/components/upload/SessionHistory'
import { useBackendStatus } from '@/hooks/useBackendStatus'
import { usePrediction, type PredictionState } from '@/hooks/usePrediction'
import { DEFAULT_MAX_MB, isDicom, validateFile } from '@/lib/validateFile'
import { API_BASE_URL } from '@/services/predictionApi'
import type { BackendStatus } from '@/types/prediction'

const HISTORY_LIMIT = 12

// Recharts is a large dependency; load the model card (its only user) in its own chunk.
const ModelCard = lazy(() => import('@/components/prediction/ModelCard').then((m) => ({ default: m.ModelCard })))

function blockedReason(file: File | null, status: BackendStatus): string | null {
  if (!file) return 'Choose an image first.'
  switch (status) {
    case 'checking':
      return 'Connecting to the API…'
    case 'offline':
      return 'The API is offline. Start it, then try again.'
    case 'no-model':
      return 'No trained model for this scan type yet.'
    default:
      return null
  }
}

/** Gentle one-time entrance, staggered by column. */
const enter = (i: number) => ({
  initial: { opacity: 0, y: 8 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.35, delay: 0.05 * i, ease: [0.2, 0.7, 0.2, 1] as const },
})

export default function App() {
  const [scanKey, setScanKey] = useState<string | null>(null)
  const { status, info, scanTypes } = useBackendStatus(scanKey)
  const { state, run, reset } = usePrediction()
  const selectedScan = scanTypes.find((s) => s.key === scanKey) ?? scanTypes.find((s) => s.is_default) ?? null
  const scan = info?.scan_type ?? selectedScan

  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [activeId, setActiveId] = useState<number | null>(null)
  const nextId = useRef(1)

  const maxMb = info?.max_upload_mb ?? DEFAULT_MAX_MB
  const allowDicom = info?.supported_formats.includes('dicom') ?? false
  const running = state.status === 'loading'

  // Object URL for the preview; always revoked when the file changes or the app unmounts.
  useEffect(() => {
    if (!file || isDicom(file)) {
      setPreviewUrl(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const handleSelect = useCallback(
    (picked: File) => {
      reset()
      setActiveId(null)
      const check = validateFile(picked, maxMb, allowDicom)
      if (!check.ok) {
        setFile(null)
        setFileError(check.message ?? 'This file can’t be used.')
        toast.error('File not accepted', { description: check.message })
        return
      }
      setFileError(null)
      setFile(picked)
    },
    [allowDicom, maxMb, reset],
  )

  const handleClear = useCallback(() => {
    reset()
    setFile(null)
    setFileError(null)
    setActiveId(null)
  }, [reset])

  const handleRun = useCallback(async () => {
    if (!file) return
    const name = file.name
    const usedScan = scan
    const result = await run(file, usedScan?.key)
    if (result) {
      const id = nextId.current++
      setHistory((h) => [{ id, fileName: name, result, scan: usedScan }, ...h].slice(0, HISTORY_LIMIT))
      setActiveId(id)
    }
  }, [file, run, scan])

  const changeScanType = useCallback(
    (key: string) => {
      if (key === (selectedScan?.key ?? null)) return
      reset()
      setActiveId(null)
      setScanKey(key)
    },
    [reset, selectedScan],
  )

  // surface failures as a toast as well as inline
  useEffect(() => {
    if (state.status === 'error') toast.error('Reading failed', { description: state.error.message })
  }, [state])

  const selectHistory = useCallback(
    (id: number) => {
      reset()
      setActiveId(id)
    },
    [reset],
  )

  const active = history.find((h) => h.id === activeId) ?? null
  // A reading from history is shown with the classes of the scan type that produced it.
  const shownScan = active?.scan ?? scan
  const shown: PredictionState =
    state.status === 'loading' || state.status === 'error'
      ? state
      : active
        ? { status: 'success', result: active.result }
        : { status: 'idle' }
  // Held-out metrics belong to the currently loaded model; hide them for history items from another scan type.
  const evaluation = !active || active.scan?.key === scan?.key ? (info?.evaluation ?? null) : null

  return (
    <DashboardLayout header={<Header status={status} info={info} />}>
      {(status === 'offline' || status === 'no-model') && (
        <p role="status" className="border-l-2 border-[#B7791F] bg-card px-3 py-2 text-sm">
          {status === 'offline' ? (
            <>
              No answer from the API at <span className="num">{API_BASE_URL}</span>. Start it with{' '}
              <code className="num rounded-sm bg-secondary px-1.5 py-0.5 text-xs">uvicorn backend.main:app --port 8000</code>.
            </>
          ) : (
            <>
              No trained model for <span className="font-medium">{scan?.title ?? 'this scan type'}</span> yet. Train one with{' '}
              <code className="num rounded-sm bg-secondary px-1.5 py-0.5 text-xs">python -m backend.train_hybrid --scan-type {scan?.key ?? 'kidney_ct'}</code> and restart the API.
            </>
          )}
        </p>
      )}

      <div className="grid gap-4 lg:grid-cols-[260px_minmax(0,1fr)] xl:grid-cols-[260px_minmax(0,1fr)_360px]">
        <motion.div {...enter(0)} className="min-w-0 space-y-4 lg:row-span-2 xl:row-span-1">
          <ScanTypePicker scanTypes={scanTypes} value={selectedScan?.key ?? null} onChange={changeScanType} disabled={running} />
          <ImageUpload
            file={file}
            previewUrl={previewUrl}
            maxMb={maxMb}
            allowDicom={allowDicom}
            validationError={fileError}
            running={running}
            canRun={file !== null && status === 'ready'}
            blockedReason={blockedReason(file, status)}
            onSelect={handleSelect}
            onClear={handleClear}
            onRun={() => void handleRun()}
          />
          <SessionHistory entries={history} activeId={activeId} onSelect={selectHistory} />
        </motion.div>

        <motion.div {...enter(1)} className="min-w-0">
          <GradCAMViewer state={shown} fileName={active?.fileName ?? file?.name ?? null} scan={shownScan} />
        </motion.div>

        <motion.div {...enter(2)} className="min-w-0">
          <PredictionPanel
            state={shown}
            evaluation={evaluation}
            evaluationNote={info?.evaluation_note ?? null}
            scan={shownScan}
            onRetry={file ? () => void handleRun() : undefined}
          />
        </motion.div>
      </div>

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_minmax(0,0.9fr)]">
        <motion.div {...enter(3)} className="min-w-0"><QuantumTelemetry state={shown} /></motion.div>
        <motion.div {...enter(4)} className="min-w-0">
          <Suspense fallback={<div className="panel h-72" aria-hidden="true" />}>
            <ModelCard evaluation={info?.evaluation ?? null} note={info?.evaluation_note ?? null} scan={scan} />
          </Suspense>
        </motion.div>
        <motion.div {...enter(5)} className="min-w-0 md:col-span-2 xl:col-span-1"><InferenceMetrics state={shown} info={info} status={status} /></motion.div>
      </div>
    </DashboardLayout>
  )
}
