import { cn } from '@/lib/utils'
import type { BackendStatus, ModelInfo } from '@/types/prediction'

const STATUS: Record<BackendStatus, { label: string; dot: string; pulse?: boolean }> = {
  checking: { label: 'Connecting', dot: 'bg-graphite', pulse: true },
  offline: { label: 'API offline', dot: 'bg-destructive' },
  'no-model': { label: 'No trained model', dot: 'bg-[#B7791F]' },
  ready: { label: 'Model loaded', dot: 'bg-[#2F855A]' },
}

interface HeaderProps {
  status: BackendStatus
  info: ModelInfo | null
}

const readerLabel = (info: ModelInfo | null) =>
  info?.scan_type ? `${info.scan_type.organ} ${info.scan_type.modality.toLowerCase() === 'ct' ? 'CT' : info.scan_type.modality.toLowerCase()} reader` : 'Scan reader'

export function Header({ status, info }: HeaderProps) {
  const s = STATUS[status]
  const arch = info?.architecture
  const pipeline = arch
    ? `ResNet-18 → ${arch.head === 'quantum' ? `${arch.n_qubits}-qubit VQC · ${arch.n_layers} layers` : 'classical head'} → linear`
    : 'ResNet-18 → 4-qubit VQC → linear'

  return (
    <header className="border-b border-rule bg-lightbox/90 backdrop-blur supports-[backdrop-filter]:bg-lightbox/75">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-end justify-between gap-3 px-4 py-4 sm:px-6">
        <div className="min-w-0">
          <p className="label">{readerLabel(info)}</p>
          <h1 className="mt-1 font-display text-xl leading-tight font-semibold tracking-tight [font-stretch:92%] sm:text-2xl">
            Hybrid Classical-Quantum Cyst Disease Prediction
          </h1>
          <p className="num mt-1 text-xs text-graphite">{pipeline}</p>
        </div>
        <div className="flex items-center gap-4">
          {info?.device && status === 'ready' && <span className="num text-xs text-graphite">{info.device}</span>}
          <span role="status" aria-live="polite" className="inline-flex items-center gap-2 text-sm font-medium">
            <span className="relative flex size-2.5" aria-hidden="true">
              {s.pulse && <span className={cn('absolute inline-flex size-full animate-ping rounded-full opacity-60', s.dot)} />}
              <span className={cn('relative inline-flex size-2.5 rounded-full', s.dot)} />
            </span>
            {s.label}
          </span>
        </div>
      </div>
    </header>
  )
}
