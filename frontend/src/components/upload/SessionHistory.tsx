import { AnimatePresence, motion } from 'motion/react'
import { classMeta } from '@/lib/classes'
import { cn } from '@/lib/utils'
import { isSafeImageUri } from '@/services/predictionApi'
import type { PredictionResponse, ScanTypeInfo } from '@/types/prediction'

export interface HistoryEntry {
  id: number
  fileName: string
  result: PredictionResponse
  /** Scan type (model) that produced this reading. */
  scan: ScanTypeInfo | null
}

interface SessionHistoryProps {
  entries: HistoryEntry[]
  activeId: number | null
  onSelect: (id: number) => void
}

/** Readings from this browser session only (kept in memory, never sent anywhere). */
export function SessionHistory({ entries, activeId, onSelect }: SessionHistoryProps) {
  return (
    <section aria-label="Readings this session" className="panel">
      <div className="flex items-center justify-between border-b border-rule px-4 py-2.5">
        <h2 className="label !text-ink">This session</h2>
        <span className="num text-[11px] text-graphite">{entries.length}</span>
      </div>
      {entries.length === 0 ? (
        <p className="p-4 text-xs text-graphite">Readings you make appear here so you can flip back between images. Nothing is stored after you close the tab.</p>
      ) : (
        <ul className="max-h-[360px] space-y-1 overflow-y-auto p-2">
          <AnimatePresence initial={false}>
            {entries.map((e) => {
              const meta = classMeta(e.result.diagnosis, e.result.class_index, e.scan)
              const active = e.id === activeId
              return (
                <motion.li key={e.id} layout initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <button
                    type="button"
                    onClick={() => onSelect(e.id)}
                    aria-current={active ? 'true' : undefined}
                    className={cn(
                      'flex w-full items-center gap-3 rounded-sm px-2 py-1.5 text-left transition-colors hover:bg-secondary focus-visible:outline-2 focus-visible:outline-ring',
                      active && 'bg-secondary',
                    )}
                  >
                    {isSafeImageUri(e.result.preprocessed_image_base64) && (
                      <img src={e.result.preprocessed_image_base64} alt="" className="size-10 shrink-0 rounded-[2px] bg-film" />
                    )}
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-xs">{e.fileName}</span>
                      <span className="flex items-center gap-1.5 text-xs font-medium">
                        <span className="size-2 rounded-full" style={{ backgroundColor: meta.color }} aria-hidden="true" />
                        {meta.short}
                        <span className="num font-normal text-graphite">{e.result.confidence_percent.toFixed(1)}%</span>
                        {e.scan && <span className="num ml-auto text-[10px] font-normal text-graphite uppercase">{e.scan.modality === 'Ultrasound' ? 'US' : e.scan.modality}</span>}
                      </span>
                    </span>
                  </button>
                </motion.li>
              )
            })}
          </AnimatePresence>
        </ul>
      )}
    </section>
  )
}
