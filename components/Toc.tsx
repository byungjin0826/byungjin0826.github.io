'use client'

import { useEffect, useState } from 'react'
import type { TocItem } from '@/lib/content-types'

/** 목차. 지금 읽는 자리의 제목을 표시한다 */
export default function Toc({ items }: { items: TocItem[] }) {
  const [now, setNow] = useState(items[0]?.url)
  const top = Math.min(...items.map((t) => t.depth))

  useEffect(() => {
    const mark = () => {
      const passed = items.filter((t) => {
        const el = document.getElementById(decodeURIComponent(t.url.slice(1)))
        return el && el.getBoundingClientRect().top < 120
      })
      setNow((passed.at(-1) ?? items[0])?.url)
    }
    document.addEventListener('scroll', mark, { passive: true })
    mark()
    return () => document.removeEventListener('scroll', mark)
  }, [items])

  return (
    <ul className="toc">
      {items.map((t) => (
        <li className={t.depth > top ? 'is-sub' : undefined} key={t.url}>
          <a href={t.url} aria-current={t.url === now ? 'true' : undefined}>
            {t.value}
          </a>
        </li>
      ))}
    </ul>
  )
}
