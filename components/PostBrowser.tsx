'use client'

import { useRef, useState } from 'react'
import PostList from './PostList'
import { Icon } from '@/css/ui-system/icons'
import { CATEGORIES, type PostItem } from '@/lib/posts'

/** 분류와 검색어로 글을 거른다. skipFirst 는 위에 따로 보인 최근 글을 거르지 않은 목록에서 뺀다 */
export default function PostBrowser({
  posts,
  skipFirst = false,
}: {
  posts: PostItem[]
  skipFirst?: boolean
}) {
  const [category, setCategory] = useState<string>('전체')
  const [query, setQuery] = useState('')
  const input = useRef<HTMLInputElement>(null)

  const word = query.trim().toLowerCase()
  const all = category === '전체' && !word
  const shown = all
    ? posts.slice(skipFirst ? 1 : 0)
    : posts.filter(
        (p) =>
          (category === '전체' || p.category === category) &&
          [p.title, p.summary, ...p.tags].join(' ').toLowerCase().includes(word)
      )

  const reset = () => {
    setCategory('전체')
    setQuery('')
    input.current?.focus()
  }

  return (
    <div className="post-browser">
      <div className="post-filter">
        <div className="chip-list" role="group" aria-label="분류">
          {CATEGORIES.map((c) => (
            <button
              className="chip"
              type="button"
              key={c}
              aria-pressed={category === c}
              onClick={() => setCategory(c)}
            >
              {c}
            </button>
          ))}
        </div>
        <label className="search-box">
          <Icon name="search" />
          <input
            type="search"
            ref={input}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="글 찾기"
            aria-label="글 찾기"
            autoComplete="off"
          />
        </label>
      </div>
      <p className="section-label">
        {all ? (skipFirst ? '지난 글' : '모든 글') : '찾은 글'}{' '}
        <span role="status">{shown.length}편</span>
      </p>
      {shown.length > 0 ? (
        <PostList posts={shown} />
      ) : (
        <div className="empty">
          <Icon name="search" className="empty-icon" />
          <p className="empty-text">맞는 글이 없어요. 검색어를 바꿔 보세요</p>
          <button className="btn btn-secondary btn-sm" type="button" onClick={reset}>
            모든 글 보기
          </button>
        </div>
      )}
    </div>
  )
}
