import { motion } from 'motion/react'
import type { PredictionState } from '@/hooks/usePrediction'

/** Signed fixed-precision number so columns align: +0.1234 / −0.5678. */
const signed = (v: number, digits = 3) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}`

/**
 * One vertical gauge per qubit. ⟨Z⟩ = +1 means the qubit reads |0⟩, −1 means |1⟩, so the marker
 * sits between those poles — the physics, not a percentage bar.
 */
function QubitGauge({ index, z, theta }: { index: number; z: number; theta: number }) {
  const clamped = Math.max(-1, Math.min(1, z))
  const top = ((1 - clamped) / 2) * 100 // 0% = |0⟩ at the top
  return (
    <div className="flex flex-col items-center gap-1.5">
      <span className="num text-[11px] text-graphite">|0⟩</span>
      <div
        role="meter"
        aria-label={`Qubit ${index}: Pauli-Z expectation`}
        aria-valuemin={-1}
        aria-valuemax={1}
        aria-valuenow={clamped}
        aria-valuetext={signed(clamped)}
        className="relative h-28 w-2 rounded-full bg-secondary"
      >
        <div className="absolute top-1/2 left-1/2 h-px w-4 -translate-x-1/2 bg-graphite/50" aria-hidden="true" />
        <motion.div
          aria-hidden="true"
          className="absolute left-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-ink shadow-[0_0_0_1px_var(--ink)]"
          initial={{ top: '50%' }}
          animate={{ top: `${top}%` }}
          transition={{ type: 'spring', stiffness: 120, damping: 18, delay: index * 0.06 }}
        />
      </div>
      <span className="num text-[11px] text-graphite">|1⟩</span>
      <span className="num mt-1 text-xs font-medium">q{index}</span>
      <span className="num text-[11px]">{signed(clamped)}</span>
      <span className="num text-[11px] text-graphite">θ {signed(theta, 2)}</span>
    </div>
  )
}

export function QuantumTelemetry({ state }: { state: PredictionState }) {
  const t = state.status === 'success' ? state.result.quantum_telemetry : null
  return (
    <section aria-label="Circuit read-out" className="panel">
      <div className="flex items-center justify-between border-b border-rule px-4 py-2.5">
        <h2 className="label !text-ink">Circuit read-out</h2>
        {t && <span className="num text-[11px] text-graphite">{t.num_qubits} qubits · {t.num_layers} layers</span>}
      </div>
      <div className="p-4">
        {state.status === 'success' && !t && (
          <p className="text-sm text-graphite">This checkpoint uses the classical head, so there is no circuit to read out.</p>
        )}
        {!t && state.status !== 'success' && (
          <p className="text-sm text-graphite">After a reading, each qubit’s measured state appears here.</p>
        )}
        {t && (
          <>
            <div className="flex justify-around gap-2">
              {t.pauli_z_expectations.map((z, i) => (
                <QubitGauge key={i} index={i} z={z} theta={t.encoding_angles_rad[i]} />
              ))}
            </div>
            <p className="mt-4 text-xs leading-relaxed text-graphite">
              ⟨Z⟩ per qubit after the variational circuit; θ is the angle each image feature was encoded as. These are the
              four features the final layer turns into scores — not probabilities and not confidence.
            </p>
          </>
        )}
      </div>
    </section>
  )
}
