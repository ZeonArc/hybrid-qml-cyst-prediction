import { useState } from 'react'
import { ChevronDown } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'

/** Always-visible research-use band. The short line never hides; the full limits expand on demand. */
export function Disclaimer() {
  const [open, setOpen] = useState(false)
  return (
    <div role="note" aria-label="Research use notice" className="bg-ink text-[#F3F6F8]">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-x-3 gap-y-1 px-4 py-1.5 text-xs sm:px-6">
        <span className="label !text-[#F3F6F8]/70">Research use only</span>
        <span className="text-[#F3F6F8]/90">Not a medical device. Readings are unvalidated and must not inform diagnosis or treatment.</span>
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          aria-expanded={open}
          className="ml-auto inline-flex items-center gap-1 rounded-sm text-[#F3F6F8]/80 underline-offset-4 hover:text-white hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
        >
          Limits of this model
          <ChevronDown className={`size-3.5 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
        </button>
      </div>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            <p className="mx-auto max-w-[1440px] px-4 pb-3 text-xs leading-relaxed text-[#F3F6F8]/80 sm:px-6">
              Each model is trained once on a single public dataset without patient identifiers. It has not been externally
              validated, calibrated, assessed for bias or reviewed by any regulator. Scores are softmax outputs, not
              probabilities of being right. Grad-CAM shows regions that influenced the model, not where a lesion is.
              Scans are processed in memory and are not stored.
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
