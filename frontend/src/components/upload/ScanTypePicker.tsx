import { motion } from 'motion/react'
import { cn } from '@/lib/utils'
import type { ScanTypeStatus } from '@/types/prediction'

interface ScanTypePickerProps {
  scanTypes: ScanTypeStatus[]
  value: string | null
  onChange: (key: string) => void
  disabled?: boolean
}

/** Choose which trained model reads the image. Each scan type has its own model and classes. */
export function ScanTypePicker({ scanTypes, value, onChange, disabled }: ScanTypePickerProps) {
  if (scanTypes.length === 0) return null
  return (
    <section aria-label="Scan type" className="panel">
      <div className="flex items-center justify-between border-b border-rule px-4 py-2.5">
        <h2 id="scan-type-label" className="label !text-ink">Scan type</h2>
        <span className="num text-[11px] text-graphite">{scanTypes.filter((s) => s.model_ready).length}/{scanTypes.length} trained</span>
      </div>
      <div role="radiogroup" aria-labelledby="scan-type-label" className="space-y-1 p-2">
        {scanTypes.map((s) => {
          const active = s.key === value
          return (
            <button
              key={s.key}
              type="button"
              role="radio"
              aria-checked={active}
              disabled={disabled}
              onClick={() => onChange(s.key)}
              className={cn(
                'relative flex w-full items-start gap-3 rounded-sm px-2.5 py-2 text-left transition-colors hover:bg-secondary focus-visible:outline-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-60',
              )}
            >
              {active && (
                <motion.span
                  layoutId="scan-type-active"
                  className="absolute inset-0 rounded-sm border border-ink/15 bg-secondary"
                  transition={{ type: 'spring', stiffness: 400, damping: 34 }}
                  aria-hidden="true"
                />
              )}
              <span className="num relative mt-0.5 w-9 shrink-0 text-[10px] tracking-wide text-graphite uppercase">
                {s.modality === 'Ultrasound' ? 'US' : s.modality}
              </span>
              <span className="relative min-w-0 flex-1">
                <span className={cn('block text-sm', active ? 'font-semibold' : '')}>{s.title}</span>
                <span className="block text-[11px] text-graphite">
                  {s.classes.length} classes · {s.model_ready ? 'model ready' : 'not trained yet'}
                </span>
              </span>
              <span
                className={cn('relative mt-1.5 size-2 shrink-0 rounded-full', s.model_ready ? 'bg-[#2F855A]' : 'bg-[#B7791F]')}
                aria-hidden="true"
              />
            </button>
          )
        })}
      </div>
    </section>
  )
}
