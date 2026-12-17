import { useId, useRef, useState, type DragEvent } from 'react'
import { FileImage, LoaderCircle, ScanLine, Upload, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { formatBytes, isDicom } from '@/lib/validateFile'

interface ImageUploadProps {
  file: File | null
  /** Object URL for PNG/JPEG preview (null for DICOM, which browsers cannot render). */
  previewUrl: string | null
  maxMb: number
  allowDicom: boolean
  validationError: string | null
  running: boolean
  canRun: boolean
  /** Why reading is unavailable, shown under the button. */
  blockedReason: string | null
  onSelect: (file: File) => void
  onClear: () => void
  onRun: () => void
}

export function ImageUpload({
  file, previewUrl, maxMb, allowDicom, validationError, running, canRun, blockedReason, onSelect, onClear, onRun,
}: ImageUploadProps) {
  const inputId = useId()
  const hintId = useId()
  const errorId = useId()
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const accept = ['image/png', 'image/jpeg', '.png', '.jpg', '.jpeg', ...(allowDicom ? ['.dcm'] : [])].join(',')

  const handleDrop = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault()
    setDragging(false)
    if (running) return
    const dropped = e.dataTransfer.files?.[0]
    if (dropped) onSelect(dropped)
  }

  return (
    <section aria-label="Image to read" className="panel">
      <div className="border-b border-rule px-4 py-2.5">
        <h2 className="label !text-ink">Image</h2>
      </div>
      <div className="space-y-3 p-4">
        {!file ? (
          <label
            htmlFor={inputId}
            onDragOver={(e) => {
              e.preventDefault()
              if (!running) setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            className={cn(
              'flex cursor-pointer flex-col items-center gap-2 rounded-sm border border-dashed border-input bg-lightbox/60 px-4 py-7 text-center transition-colors',
              'hover:border-ink/50 has-[:focus-visible]:border-cyst has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-cyst/40',
              dragging && 'border-cyst bg-cyst/5',
            )}
          >
            <Upload className="size-5 text-graphite" aria-hidden="true" />
            <span className="text-sm font-medium">Drop a scan image or browse</span>
            <span id={hintId} className="num text-[11px] text-graphite">
              PNG · JPEG{allowDicom ? ' · DICOM' : ''} · ≤ {maxMb} MB
            </span>
          </label>
        ) : (
          <div className="flex items-start gap-3">
            {previewUrl ? (
              <img src={previewUrl} alt="Selected image" className="size-16 shrink-0 rounded-sm bg-film object-contain" />
            ) : (
              <div
                className="flex size-16 shrink-0 items-center justify-center rounded-sm bg-film text-film-ink/60"
                title={isDicom(file) ? 'Browsers cannot preview DICOM; the processed image appears after reading.' : undefined}
              >
                <FileImage className="size-5" aria-hidden="true" />
              </div>
            )}
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium" title={file.name}>{file.name}</p>
              <p className="num text-[11px] text-graphite">{formatBytes(file.size)}</p>
              <div className="mt-1.5 flex gap-3 text-xs">
                <button type="button" disabled={running} onClick={() => inputRef.current?.click()} className="text-cyst underline-offset-4 hover:underline disabled:opacity-50">
                  Replace
                </button>
                <button type="button" disabled={running} onClick={onClear} className="inline-flex items-center gap-1 text-graphite underline-offset-4 hover:text-ink hover:underline disabled:opacity-50">
                  <X className="size-3" aria-hidden="true" /> Remove
                </button>
              </div>
            </div>
          </div>
        )}

        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept={accept}
          disabled={running}
          className="sr-only"
          aria-describedby={`${hintId}${validationError ? ` ${errorId}` : ''}`}
          onChange={(e) => {
            const picked = e.target.files?.[0]
            if (picked) onSelect(picked)
            e.target.value = '' // allow re-selecting the same file
          }}
        />

        {validationError && (
          <p id={errorId} role="alert" className="text-sm text-destructive">{validationError}</p>
        )}

        <Button size="lg" className="h-10 w-full rounded-sm" disabled={!canRun || running} aria-busy={running} onClick={onRun}>
          {running ? (
            <><LoaderCircle className="animate-spin" aria-hidden="true" /> Reading…</>
          ) : (
            <><ScanLine aria-hidden="true" /> Read scan</>
          )}
        </Button>
        {blockedReason && !running && <p className="text-xs text-graphite">{blockedReason}</p>}
      </div>
    </section>
  )
}
