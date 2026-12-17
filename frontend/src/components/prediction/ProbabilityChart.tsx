import NumberFlow from '@number-flow/react'
import { motion } from 'motion/react'
import { classMeta, pct } from '@/lib/classes'
import type { Evaluation, ScanTypeInfo } from '@/types/prediction'

interface ProbabilityChartProps {
  /** Softmax scores in percent keyed by class name (from the backend). */
  probabilities: Record<string, number>
  predictedClass: string
  evaluation: Evaluation | null
  scan: ScanTypeInfo | null
}

/** One row per class: animated bar in the class colour, score, and the held-out recall for context. */
export function ProbabilityChart({ probabilities, predictedClass, evaluation, scan }: ProbabilityChartProps) {
  const rows = Object.entries(probabilities)
  return (
    <ul className="space-y-3" aria-label="Score for each class">
      {rows.map(([name, value], i) => {
        const meta = classMeta(name, i, scan)
        const isTop = name === predictedClass
        const recall = evaluation?.per_class.find((c) => c.class_name === name)?.recall
        return (
          <li key={name}>
            <div className="flex items-baseline justify-between gap-3 text-sm">
              <span className={isTop ? 'font-semibold' : 'text-graphite'}>{name}</span>
              <span className="num text-sm">
                <NumberFlow value={value / 100} format={{ style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 }} />
              </span>
            </div>
            <div className="mt-1.5 h-2 overflow-hidden rounded-[2px] bg-secondary" aria-hidden="true">
              <motion.div
                className="h-full rounded-[2px]"
                style={{ backgroundColor: meta.color, opacity: isTop ? 1 : 0.55 }}
                initial={{ width: 0 }}
                animate={{ width: `${Math.max(value, 0.4)}%` }}
                transition={{ type: 'spring', stiffness: 140, damping: 22, delay: i * 0.05 }}
              />
            </div>
            {recall !== undefined && (
              <p className="num mt-1 text-[11px] text-graphite">found {pct(recall)} of held-out {meta.short.toLowerCase()} cases</p>
            )}
          </li>
        )
      })}
    </ul>
  )
}
