import { Button } from '@/components/ui/button'
import type { ApiError } from '@/types/prediction'

function titleFor(error: ApiError): string {
  switch (error.kind) {
    case 'network':
      return 'The API can’t be reached'
    case 'timeout':
      return 'The API took too long to answer'
    case 'invalid-response':
      return 'The API sent an unexpected response'
    case 'http':
      switch (error.status) {
        case 400:
          return 'The upload was rejected'
        case 413:
          return 'The file is too large'
        case 415:
          return 'This file type isn’t supported'
        case 422:
          return 'The image couldn’t be decoded'
        case 503:
          return 'No trained model is loaded'
        default:
          return 'The reading failed'
      }
    default:
      return 'The reading failed'
  }
}

interface ErrorMessageProps {
  error: ApiError | { message: string }
  title?: string
  onRetry?: () => void
}

export function ErrorMessage({ error, title, onRetry }: ErrorMessageProps) {
  const heading = title ?? ('kind' in error ? titleFor(error as ApiError) : 'Something went wrong')
  return (
    <div role="alert" className="space-y-2 border-l-2 border-destructive pl-3">
      <p className="font-medium text-destructive">{heading}</p>
      <p className="text-sm text-ink">{error.message}</p>
      {onRetry && (
        <Button variant="outline" size="sm" onClick={onRetry}>
          Try again
        </Button>
      )}
    </div>
  )
}
