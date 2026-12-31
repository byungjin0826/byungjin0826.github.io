import { ReactNode } from 'react'
import { Icon } from '@/css/ui-system/icons'

/** 본문 강조 상자(MDX 용). tone 이름은 전에 쓴 글과 같다 */
export default function Callout({
  children,
  tone = 'accent',
  title,
}: {
  children: ReactNode
  tone?: 'accent' | 'info' | 'warning' | 'neutral'
  title?: string
}) {
  const warning = tone === 'warning'
  return (
    <div className={warning ? 'alert alert-warning' : 'alert'}>
      <Icon name={warning ? 'triangle-alert' : 'info'} className="alert-icon" />
      <div className="alert-body">
        {title && <p className="alert-title">{title}</p>}
        <div className="alert-text">{children}</div>
      </div>
    </div>
  )
}
