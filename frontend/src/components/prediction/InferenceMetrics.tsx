import NumberFlow from '@number-flow/react'
import type { PredictionState } from '@/hooks/usePrediction'
import type { BackendStatus, ModelInfo } from '@/types/prediction'

interface InferenceMetricsProps {
  state: PredictionState
  info: ModelInfo | null
  status: BackendStatus
}

const READINESS: Record<BackendStatus, string> = {
  checking: 'Connecting',
  offline: 'API offline',
  'no-model': 'No trained model',
  ready: 'Loaded',
}

export function InferenceMetrics({ state, info, status }: InferenceMetricsProps) {
  const result = state.status === 'success' ? state.result : null
  const b = result?.latency_breakdown_ms
  const arch = info?.architecture
  const rows: [string, string][] = [
    ['Model', READINESS[status]],
    ['Device', info?.device ?? '—'],
    ['Qubits · layers', arch ? `${arch.n_qubits} · ${arch.n_layers}` : '—'],
    ['Circuit parameters', info?.parameters?.quantum_circuit?.toLocaleString() ?? '—'],
    ['Trainable parameters', info?.parameters?.trainable?.toLocaleString() ?? '—'],
  ]
  return (
    <section aria-label="Run details" className="panel">
      <div className="border-b border-rule px-4 py-2.5">
        <h2 className="label !text-ink">Run details</h2>
      </div>
      <div className="space-y-4 p-4">
        <div>
          <p className="label">Server time, last reading</p>
          <p className="num mt-0.5 text-2xl font-medium">
            {result ? <><NumberFlow value={Math.round(result.inference_latency_ms)} /> <span className="text-sm text-graphite">ms</span></> : '—'}
          </p>
          {b && (
            <p className="num mt-1 text-[11px] text-graphite">
              decode+prep {b.preprocess_ms.toFixed(0)} · model{result?.gradcam_image_base64 ? '+cam' : ''} {b.model_ms.toFixed(0)} · encode {b.render_ms.toFixed(0)} ms
            </p>
          )}
        </div>
        <dl className="divide-y divide-rule text-sm">
          {rows.map(([k, v]) => (
            <div key={k} className="flex justify-between gap-3 py-1.5">
              <dt className="text-graphite">{k}</dt>
              <dd className="num text-right">{v}</dd>
            </div>
          ))}
        </dl>
        {info?.checkpoint?.provenance && (
          <p className="text-[11px] leading-relaxed text-graphite">
            Checkpoint: {info.checkpoint.provenance}
            {info.checkpoint.is_smoke_test && ' (pipeline test — not a real model)'}
          </p>
        )}
        <p className="text-[11px] text-graphite">One request on this machine; not a benchmark.</p>
      </div>
    </section>
  )
}
