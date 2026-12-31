'use client'

import { useEffect, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import '@/css/ui-system/overlay.js'
import { Icon } from '@/css/ui-system/icons'
import siteMetadata from '@/data/siteMetadata'
import { dayLabel } from '@/lib/posts'

interface Doc {
  title: string
  date: string
  tags: string[]
  summary?: string
  path: string
}

/** 글 찾기 — 단추나 ⌘K(Ctrl K)로 연다. 자료는 빌드가 만든 search.json 이다 */
export default function SearchDialog() {
  const router = useRouter()
  const dialog = useRef<HTMLDialogElement>(null)
  const [docs, setDocs] = useState<Doc[] | null>(null)
  const [failed, setFailed] = useState(false)
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)

  const open = async () => {
    if (dialog.current?.open) return
    setQuery('')
    setActive(0)
    dialog.current?.showModal()
    if (docs) return
    setFailed(false)
    try {
      const res = await fetch(`/${siteMetadata.search.kbarConfig.searchDocumentsPath}`)
      if (!res.ok) throw new Error(String(res.status))
      setDocs(await res.json())
    } catch {
      setFailed(true)
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        open()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const word = query.trim().toLowerCase()
  const found = (docs ?? []).filter((d) =>
    [d.title, d.summary ?? '', ...d.tags].join(' ').toLowerCase().includes(word)
  )
  const go = (d?: Doc) => {
    if (!d) return
    dialog.current?.close()
    router.push(`/${d.path}`)
  }
  const move = (to: number) => {
    setActive(to)
    document.getElementById(`search-${to}`)?.scrollIntoView({ block: 'nearest' })
  }
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.nativeEvent.isComposing || !found.length) return
    if (e.key === 'ArrowDown') move((active + 1) % found.length)
    else if (e.key === 'ArrowUp') move((active - 1 + found.length) % found.length)
    else if (e.key === 'Enter') go(found[active])
    else return
    e.preventDefault()
  }

  const status = failed
    ? '글 목록을 불러오지 못했어요. 창을 닫고 다시 열어 주세요'
    : !docs
      ? '글 목록을 불러오고 있어요'
      : found.length
        ? ''
        : '맞는 글이 없어요. 검색어를 바꿔 보세요'

  return (
    <>
      <button className="icon-btn" type="button" aria-label="글 찾기" onClick={open}>
        <Icon name="search" />
      </button>
      <dialog
        className="dialog dialog-md palette"
        ref={dialog}
        aria-label="글 찾기"
        data-ask-close="no"
      >
        <div className="palette-head">
          <input
            className="palette-input"
            type="text"
            role="combobox"
            aria-label="글 찾기"
            aria-expanded={found.length > 0}
            aria-controls="search-list"
            aria-activedescendant={found.length ? `search-${active}` : undefined}
            placeholder="제목, 요약, 태그로 찾기"
            autoComplete="off"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setActive(0)
            }}
            onKeyDown={onKeyDown}
          />
          <button
            className="icon-btn icon-btn-sm"
            type="button"
            data-dialog-close
            aria-label="닫기"
          >
            <Icon name="x" />
          </button>
        </div>
        <ul className="palette-list" id="search-list" role="listbox" aria-label="찾은 글">
          {found.map((d, i) => (
            // 키보드는 입력 칸에서 위아래 화살표와 Enter 로 다룬다
            // eslint-disable-next-line jsx-a11y/click-events-have-key-events
            <li
              className="palette-row"
              id={`search-${i}`}
              key={d.path}
              role="option"
              aria-selected={i === active}
              onClick={() => go(d)}
            >
              <span className="palette-name">{d.title}</span>
              <span className="palette-sub">{dayLabel(d.date)}</span>
            </li>
          ))}
        </ul>
        <p className="palette-status" role="status">
          {status}
        </p>
      </dialog>
    </>
  )
}
