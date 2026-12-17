import { Skeleton } from '@/components/ui/skeleton'

interface LoadingStateProps {
  label?: string
  rows?: number
}

/** Announced politely to screen readers while a request is in flight. */
export function LoadingState({ label = 'Reading scan…', rows = 3 }: LoadingStateProps) {
  return (
    <div role="status" aria-live="polite" className="space-y-4">
      <p className="num text-xs text-graphite">{label}</p>
      <div className="space-y-3" aria-hidden="true">
        <Skeleton className="h-12 w-1/2 rounded-sm bg-secondary" />
        {Array.from({ length: rows }, (_, i) => (
          <Skeleton key={i} className="h-4 w-full rounded-sm bg-secondary" />
        ))}
      </div>
    </div>
  )
}
