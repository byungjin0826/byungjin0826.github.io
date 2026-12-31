'use client'

import { ThemeProvider } from 'next-themes'
import siteMetadata from '@/data/siteMetadata'

export function ThemeProviders({ children }: { children: React.ReactNode }) {
  return (
    // 공통 디자인은 data-theme 을, 댓글과 Tailwind 는 class 를 본다
    <ThemeProvider
      attribute={['class', 'data-theme']}
      defaultTheme={siteMetadata.theme}
      enableSystem
      disableTransitionOnChange
    >
      {children}
    </ThemeProvider>
  )
}
