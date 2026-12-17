import { useCallback, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'
import { motion } from 'motion/react'
import { Slider } from '@/components/ui/slider'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'
import type { PredictionState } from '@/hooks/usePrediction'
import type { ScanTypeInfo } from '@/types/prediction'
import { classMeta } from '@/lib/classes'
import { isSafeImageUri } from '@/services/predictionApi'

type Mode = 'compare' | 'heatmap' | 'input'

interface GradCAMViewerProps {
  state: PredictionState
  fileName: string | null
  scan: ScanTypeInfo | null
}

/** Small mono annotation in a corner of the film, like a DICOM viewer overlay. */
function Corner({ className, children }: { className: string; children: ReactNode }) {
  return (
    <div className={`num pointer-events-none absolute z-20 text-[10px] leading-snug tracking-wide text-film-ink/85 uppercase sm:text-[11px] ${className}`}>
      {children}
    </div>
  )
}

/** Registration marks drawn on the empty film. */
function Crosshairs() {
  return (
    <svg className="absolute inset-0 size-full text-film-ink/15" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      <path d="M50 44v12M44 50h12" stroke="currentColor" strokeWidth="0.3" fill="none" />
      <circle cx="50" cy="50" r="22" stroke="currentColor" strokeWidth="0.2" fill="none" strokeDasharray="1 1.5" />
    </svg>
  )
}

export function GradCAMViewer({ state, fileName, scan }: GradCAMViewerProps) {
  const [mode, setMode] = useState<Mode>('compare')
  const [split, setSplit] = useState(50)
  const [strength, setStrength] = useState(100)
  const wellRef = useRef<HTMLDivElement>(null)
  const dragging = useRef(false)

  const result = state.status === 'success' ? state.result : null
  const cam = result && isSafeImageUri(result.gradcam_image_base64) ? result.gradcam_image_base64 : null
  const input = result && isSafeImageUri(result.preprocessed_image_base64) ? result.preprocessed_image_base64 : null
  const effectiveMode: Mode = cam ? mode : 'input'
  const verdict = result ? classMeta(result.diagnosis, result.class_index, scan) : null

  const setFromPointer = useCallback((clientX: number) => {
    const rect = wellRef.current?.getBoundingClientRect()
    if (!rect) return
    setSplit(Math.min(100, Math.max(0, ((clientX - rect.left) / rect.width) * 100)))
  }, [])

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (effectiveMode !== 'compare') return
    dragging.current = true
    e.currentTarget.setPointerCapture(e.pointerId)
    setFromPointer(e.clientX)
  }
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (dragging.current) setFromPointer(e.clientX)
  }
  const onPointerUp = () => {
    dragging.current = false
  }
  const onHandleKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 10 : 2
    if (e.key === 'ArrowLeft') setSplit((s) => Math.max(0, s - step))
    else if (e.key === 'ArrowRight') setSplit((s) => Math.min(100, s + step))
    else if (e.key === 'Home') setSplit(0)
    else if (e.key === 'End') setSplit(100)
    else return
    e.preventDefault()
  }

  return (
    <section aria-label="Scan viewer" className="panel flex flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule px-4 py-2.5">
        <h2 className="label !text-ink">Light box</h2>
        <Tabs value={effectiveMode} onValueChange={(v) => setMode(v as Mode)}>
          <TabsList aria-label="Viewer mode" className="h-8 bg-secondary">
            <TabsTrigger value="compare" disabled={!cam} className="px-2.5 text-xs data-active:bg-card data-active:font-semibold data-active:text-ink">Compare</TabsTrigger>
            <TabsTrigger value="heatmap" disabled={!cam} className="px-2.5 text-xs data-active:bg-card data-active:font-semibold data-active:text-ink">Grad-CAM</TabsTrigger>
            <TabsTrigger value="input" disabled={!input} className="px-2.5 text-xs data-active:bg-card data-active:font-semibold data-active:text-ink">Model input</TabsTrigger>
          </TabsList>
        </Tabs>
      </div>

      {/* film well */}
      <div className="bg-film p-3 sm:p-5">
        <div
          ref={wellRef}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          className={`relative mx-auto aspect-square w-full max-w-[600px] touch-none overflow-hidden select-none ${effectiveMode === 'compare' && cam ? 'cursor-ew-resize' : ''}`}
        >
          {!input && <Crosshairs />}

          {input && (
            <img src={input} alt="Preprocessed 224 by 224 CLAHE-enhanced image the model received" className="absolute inset-0 size-full object-contain" draggable={false} />
          )}
          {cam && effectiveMode !== 'input' && (
            <img
              src={cam}
              alt="Grad-CAM heat-map overlaid on the image"
              draggable={false}
              className="absolute inset-0 size-full object-contain"
              style={{
                opacity: strength / 100,
                clipPath: effectiveMode === 'compare' ? `inset(0 0 0 ${split}%)` : undefined,
              }}
            />
          )}

          {/* wipe handle */}
          {cam && effectiveMode === 'compare' && (
            <div
              role="slider"
              tabIndex={0}
              aria-label="Compare model input (left) with Grad-CAM (right)"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(split)}
              aria-valuetext={`${Math.round(split)}% input`}
              onKeyDown={onHandleKey}
              className="group absolute inset-y-0 z-10 w-8 -translate-x-1/2 focus-visible:outline-none"
              style={{ left: `${split}%` }}
            >
              <div className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-white/80" />
              <div className="absolute top-1/2 left-1/2 flex h-9 w-5 -translate-x-1/2 -translate-y-1/2 items-center justify-center gap-[3px] rounded-[3px] border border-white/70 bg-film/80 group-focus-visible:ring-2 group-focus-visible:ring-white">
                <span className="h-4 w-px bg-white/80" />
                <span className="h-4 w-px bg-white/80" />
              </div>
            </div>
          )}

          {/* scan sweep while the model reads */}
          {state.status === 'loading' && (
            <motion.div
              aria-hidden="true"
              className="absolute inset-x-0 z-10 h-16 bg-gradient-to-b from-transparent via-film-ink/25 to-transparent"
              initial={{ top: '-15%' }}
              animate={{ top: ['-15%', '100%'] }}
              transition={{ duration: 1.6, repeat: Infinity, ease: 'easeInOut' }}
            />
          )}

          <Corner className="top-2 left-2.5">
            <div className="max-w-[18ch] truncate normal-case">{fileName ?? 'no image'}</div>
            <div>{scan ? `${scan.modality} · ${scan.organ} · ` : ''}224 × 224 · CLAHE</div>
          </Corner>
          <Corner className="top-2 right-2.5 text-right">
            <div>ResNet-18 · VQC</div>
            <div>{state.status === 'loading' ? 'reading…' : result ? 'read' : 'idle'}</div>
          </Corner>
          {cam && effectiveMode === 'compare' && (
            <>
              <Corner className="bottom-2 left-2.5">◂ input</Corner>
              <Corner className="right-2.5 bottom-2 text-right">grad-cam ▸</Corner>
            </>
          )}
          {verdict && effectiveMode === 'heatmap' && (
            <Corner className="right-2.5 bottom-2 text-right">cam for: {verdict.short}</Corner>
          )}

          {!input && state.status !== 'loading' && (
            <p className="absolute inset-x-0 top-[62%] text-center text-sm text-film-ink/60">
              {state.status === 'error' ? 'The reading failed — see Model reading.' : fileName ? 'Press “Read scan” to read this image.' : 'Load an image to view it here.'}
            </p>
          )}
        </div>
      </div>

      {/* controls + caveat */}
      <div className="grid gap-3 border-t border-rule px-4 py-3 sm:grid-cols-[1fr_auto] sm:items-center">
        <p className="text-xs leading-relaxed text-graphite">
          Grad-CAM marks the regions that pushed the model toward its answer. It does not locate a lesion and does not
          show that the answer is right.
          {result?.gradcam_error && <span className="mt-1 block text-destructive">{result.gradcam_error}</span>}
        </p>
        <div className={`flex min-w-[220px] items-center gap-3 ${cam && effectiveMode !== 'input' ? '' : 'invisible'}`}>
          <span className="label whitespace-nowrap" id="cam-strength">Heat-map</span>
          <Slider
            aria-labelledby="cam-strength"
            value={[strength]}
            onValueChange={(v) => setStrength(Array.isArray(v) ? v[0] : v)}
            min={0}
            max={100}
            step={5}
            className="w-28"
          />
          <div className="jet-gradient h-1.5 w-14 rounded-full" aria-hidden="true" title="Low → high influence" />
        </div>
      </div>
    </section>
  )
}
