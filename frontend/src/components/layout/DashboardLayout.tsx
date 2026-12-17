import type { ReactNode } from 'react'
import { MotionConfig } from 'motion/react'
import { Toaster } from 'sonner'
import { TooltipProvider } from '@/components/ui/tooltip'
import { Disclaimer } from './Disclaimer'

interface DashboardLayoutProps {
  header: ReactNode
  children: ReactNode
}

/** Page chrome: skip link, research-use band, header, workstation body, toasts. */
export function DashboardLayout({ header, children }: DashboardLayoutProps) {
  return (
    <MotionConfig reducedMotion="user">
      <TooltipProvider delay={150}>
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-sm focus:bg-ink focus:px-3 focus:py-2 focus:text-white"
        >
          Skip to main content
        </a>
        <Disclaimer />
        {header}
        <main id="main" className="mx-auto max-w-[1440px] space-y-4 px-4 py-4 sm:px-6 sm:py-6">
          {children}
        </main>
        <footer className="mx-auto max-w-[1440px] px-4 pb-8 text-xs text-graphite sm:px-6">
          Academic project · ResNet-18 features, a 4-qubit variational circuit simulated in PennyLane, and Grad-CAM.
          Source data: public datasets per scan type (kidney CT; ovarian ultrasound). One model per scan type.
        </footer>
        <Toaster
          position="bottom-right"
          toastOptions={{
            classNames: {
              toast: '!rounded-md !border !border-rule !bg-card !text-ink !shadow-sm !font-sans',
              description: '!text-graphite',
            },
          }}
        />
      </TooltipProvider>
    </MotionConfig>
  )
}
