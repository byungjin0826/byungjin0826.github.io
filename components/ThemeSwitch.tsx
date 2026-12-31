'use client'

import { useSyncExternalStore } from 'react'
import { useTheme } from 'next-themes'
import { Icon } from '@/css/ui-system/icons'

const subscribe = () => () => {}

export default function ThemeSwitch() {
  // 서버는 보는 사람의 테마를 모르므로, 화면이 붙은 뒤에 맞춘다
  const mounted = useSyncExternalStore(
    subscribe,
    () => true,
    () => false
  )
  const { setTheme, resolvedTheme } = useTheme()
  const dark = mounted && resolvedTheme === 'dark'

  return (
    <button
      className="icon-btn"
      type="button"
      aria-label={dark ? '밝은 화면으로 바꾸기' : '어두운 화면으로 바꾸기'}
      onClick={() => setTheme(dark ? 'light' : 'dark')}
    >
      <Icon name={dark ? 'sun' : 'moon'} />
    </button>
  )
}
