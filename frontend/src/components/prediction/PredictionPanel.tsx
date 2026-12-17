import NumberFlow from '@number-flow/react'
import { AnimatePresence, motion } from 'motion/react'
import { CircleHelp } from 'lucide-react'
import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingState } from '@/components/common/LoadingState'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { PredictionState } from '@/hooks/usePrediction'
import { classList, classMeta, pct } from '@/lib/classes'
import type { Evaluation, PredictionResponse, ScanTypeInfo } from '@/types/prediction'
import { ProbabilityChart } from './ProbabilityChart'

interface PredictionPanelProps {
  state: PredictionState
  evaluation: Evaluation | null
  evaluationNote: string | null
  scan: ScanTypeInfo | null
  onRetry?: () => void
}

/** Plain-language reliability of the call, from verified held-out metrics. */
function TrustNote({ result, evaluation, note, scan }: { result: PredictionResponse; evaluation: Evaluation | null; note: string | null; scan: ScanTypeInfo | null }) {
  if (!evaluation) {
    return (
      <p className="text-sm text-graphite">
        Reliability unknown: {note ?? 'no verified held-out metrics are available for this model.'}
      </p>
    )
  }
  const called = evaluation.per_class.find((c) => c.class_name === result.diagnosis)
  const meta = classMeta(result.diagnosis, result.class_index, scan)
  // Which misses matter most: solid lesions if the scan type has any, otherwise any abnormal finding.
  const classes = classList(scan)
  const watch = classes.some((c) => c.kind === 'solid') ? classes.filter((c) => c.kind === 'solid') : classes.filter((c) => c.kind !== 'normal')
  const missed = evaluation.per_class
    .filter((c) => c.class_name !== result.diagnosis && watch.some((w) => w.name === c.class_name) && c.recall < 0.9)
    .sort((a, b) => a.recall - b.recall)[0]
  const missedMeta = missed ? classMeta(missed.class_name, undefined, scan) : null
  return (
    <div className="space-y-2 text-sm leading-relaxed">
      {called && (
        <p>
          On {evaluation.n_samples.toLocaleString()} held-out test images, <span className="num font-medium">{pct(called.precision)}</span> of this
          model’s “{meta.short}” readings were correct.
        </p>
      )}
      {missed && missedMeta && (
        <p className="border-l-2 pl-3 text-ink" style={{ borderColor: missedMeta.color }}>
          It found only <span className="num font-medium">{pct(missed.recall)}</span> of “{missedMeta.short}” cases in
          testing, so this reading does not rule that out.
        </p>
      )}
    </div>
  )
}

export function PredictionPanel({ state, evaluation, evaluationNote, scan, onRetry }: PredictionPanelProps) {
  const result = state.status === 'success' ? state.result : null
  const meta = result ? classMeta(result.diagnosis, result.class_index, scan) : null

  return (
    <section aria-label="Model reading" className="panel flex flex-col">
      <div className="border-b border-rule px-4 py-2.5">
        <h2 className="label !text-ink">Model reading</h2>
      </div>
      <div className="flex-1 space-y-5 p-4" aria-live="polite">
        {state.status === 'idle' && (
          <p className="py-8 text-sm text-graphite">
            Load {scan ? (scan.modality === 'CT' ? 'a CT slice' : `an ${scan.modality.toLowerCase()} image`) : 'an image'} and press <span className="font-medium text-ink">Read scan</span>. The model’s answer, its
            scores and how far to trust them appear here.
          </p>
        )}

        {state.status === 'loading' && <LoadingState />}

        {state.status === 'error' && (
          <ErrorMessage
            error={state.error}
            // Retrying a rejected upload (4xx) cannot succeed; only offer it for transient failures.
            onRetry={state.error.kind === 'http' && (state.error.status ?? 500) < 500 ? undefined : onRetry}
          />
        )}

        <AnimatePresence mode="wait">
          {result && meta && (
            <motion.div
              key={`${result.diagnosis}-${result.inference_latency_ms}`}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25 }}
              className="space-y-5"
            >
              {result.is_smoke_test_checkpoint && (
                <p className="rounded-sm border border-[#B7791F]/40 bg-[#B7791F]/8 px-3 py-2 text-sm">
                  These weights come from a pipeline test on synthetic data. The reading below is meaningless.
                </p>
              )}

              <div>
                <p className="label">Reads as</p>
                <p className="display mt-1 text-5xl sm:text-6xl" style={{ color: meta.color }} data-testid="diagnosis">
                  {meta.short}
                </p>
                <p className="mt-1 text-sm text-graphite">{result.diagnosis}</p>
                <div className="mt-3 flex items-center gap-2 text-sm">
                  <span className="text-graphite">Model score</span>
                  <span className="num font-medium">
                    <NumberFlow value={result.confidence_percent / 100} format={{ style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 }} />
                  </span>
                  <Tooltip>
                    <TooltipTrigger aria-label="What the model score means" className="rounded-sm text-graphite hover:text-ink focus-visible:outline-2 focus-visible:outline-ring">
                      <CircleHelp className="size-3.5" aria-hidden="true" />
                    </TooltipTrigger>
                    <TooltipContent>
                      Softmax output of the final layer. It is not calibrated and is not the chance that the reading is right.
                    </TooltipContent>
                  </Tooltip>
                </div>
              </div>

              <ProbabilityChart probabilities={result.class_probabilities} predictedClass={result.diagnosis} evaluation={evaluation} scan={scan} />

              <div className="border-t border-rule pt-4">
                <p className="label mb-2">How far to trust this</p>
                <TrustNote result={result} evaluation={evaluation} note={evaluationNote} scan={scan} />
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </section>
  )
}
