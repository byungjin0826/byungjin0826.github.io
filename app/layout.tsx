import 'css/tailwind.css'

import { Analytics, AnalyticsConfig } from 'pliny/analytics/index.js'
import Header from '@/components/Header'
import Footer from '@/components/Footer'
import siteMetadata from '@/data/siteMetadata'
import { tokenColor } from '@/lib/token-color'
import { ThemeProviders } from './theme-providers'
import { Metadata } from 'next'
import { GA } from 'pliny/analytics/GoogleAnalytics.js'

export const metadata: Metadata = {
  metadataBase: new URL(siteMetadata.siteUrl),
  title: {
    default: siteMetadata.title,
    template: `%s | ${siteMetadata.title}`,
  },
  description: siteMetadata.description,
  openGraph: {
    title: siteMetadata.title,
    description: siteMetadata.description,
    url: './',
    siteName: siteMetadata.title,
    images: [siteMetadata.socialBanner],
    locale: 'ko_KR',
    type: 'website',
  },
  alternates: {
    canonical: './',
    types: {
      'application/rss+xml': `${siteMetadata.siteUrl}/feed.xml`,
    },
  },
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      'max-video-preview': -1,
      'max-image-preview': 'large',
      'max-snippet': -1,
    },
  },
  twitter: {
    title: siteMetadata.title,
    card: 'summary_large_image',
    images: [siteMetadata.socialBanner],
  },
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang={siteMetadata.language} data-scroll-behavior="smooth" suppressHydrationWarning>
      <meta name="google-site-verification" content="zE1hn826qsD4PvPhHw5FwPU5DglJENtomClMgLQVFek" />
      <link rel="apple-touch-icon" sizes="180x180" href="/static/favicons/apple-touch-icon.png" />
      <link rel="icon" type="image/svg+xml" href="/static/favicons/logo-monogram.svg" />
      <link rel="icon" type="image/png" sizes="32x32" href="/static/favicons/favicon-32x32.png" />
      <link rel="icon" type="image/png" sizes="16x16" href="/static/favicons/favicon-16x16.png" />
      <link rel="manifest" href="/static/favicons/site.webmanifest" />
      <link
        rel="mask-icon"
        href="/static/favicons/safari-pinned-tab.svg"
        color={tokenColor('color-indigo-600')}
      />
      <meta name="msapplication-TileColor" content={tokenColor('color-neutral-900')} />
      <meta
        name="theme-color"
        media="(prefers-color-scheme: light)"
        content={tokenColor('color-neutral-0')}
      />
      <meta
        name="theme-color"
        media="(prefers-color-scheme: dark)"
        content={tokenColor('color-night-surface')}
      />
      <link rel="alternate" type="application/rss+xml" href="/feed.xml" />
      {/* 로고 글꼴. 로고에 쓰는 글자만 받는다 */}
      <link
        rel="stylesheet"
        href="https://fonts.googleapis.com/css2?family=Spline+Sans+Mono:wght@600&text=%2Fsteps&display=swap"
      />
      <body className="app">
        <a className="skip-link" href="#main">
          본문으로 건너뛰기
        </a>
        <ThemeProviders>
          <Analytics analyticsConfig={siteMetadata.analytics as AnalyticsConfig} />
          <div className="blog-page">
            <Header />
            <main id="main">{children}</main>
            <Footer />
          </div>
          <GA googleAnalyticsId="G-BFHPHJWS4J" />
        </ThemeProviders>
      </body>
    </html>
  )
}
