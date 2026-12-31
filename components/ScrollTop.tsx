'use client'

import { useEffect, useState } from 'react'
import { Icon } from '@/css/ui-system/icons'

export default function ScrollTop() {
  const [show, setShow] = useState(false)

  useEffect(() => {
    const onScroll = () => setShow(window.scrollY > window.innerHeight)
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    // fixed 는 글쓰기 앱(blog-writer)이 미리보기에서 이 단추를 가릴 때 쓰는 이름이다
    <div className="scroll-top fixed" hidden={!show}>
      <button
        className="icon-btn"
        type="button"
        aria-label="맨 위로"
        onClick={() => window.scrollTo({ top: 0 })}
      >
        <Icon name="arrow-up" />
      </button>
    </div>
  )
}
