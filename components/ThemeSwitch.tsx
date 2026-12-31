'use client'

import { useEffect, useState } from 'react'
import { useTheme } from 'next-themes'
import { Icon } from '@/css/ui-system/icons'

export default function ThemeSwitch() {
  const [mounted, setMounted] = useState(false)
  const { setTheme, resolvedTheme } = useTheme()

  // 서버는 보는 사람의 테마를 모르므로, 화면이 붙은 뒤에 맞춘다
  useEffect(() => setMounted(true), [])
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
