'use client'

import { useRef } from 'react'
import '@/css/ui-system/overlay.js'
import { Icon } from '@/css/ui-system/icons'

export default function Pre(props: React.ComponentProps<'pre'>) {
  const pre = useRef<HTMLPreElement>(null)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(pre.current?.textContent ?? '')
      overlay.toast('코드를 복사했어요')
    } catch {
      overlay.toast('코드를 복사하지 못했어요. 직접 골라 복사해 주세요', { kind: 'danger' })
    }
  }
  return (
    <div className="code-block has-copy">
      {/* 긴 코드를 키보드로 옆으로 밀 수 있게 초점을 받는다 */}
      {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex */}
      <pre {...props} ref={pre} tabIndex={0} aria-label="코드" />
      <button
        className="icon-btn icon-btn-sm code-copy"
        type="button"
        aria-label="코드 복사"
        onClick={copy}
      >
        <Icon name="copy" />
      </button>
    </div>
  )
}
