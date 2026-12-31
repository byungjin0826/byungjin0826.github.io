import Link from '@/components/Link'
import { Icon } from '@/css/ui-system/icons'

export default function NotFound() {
  return (
    <div className="app-main region">
      <div className="empty">
        <Icon name="file-text" className="empty-icon" />
        <h1 className="empty-text">찾는 화면이 없어요. 주소가 바뀌었거나 글이 지워졌어요</h1>
        <Link className="btn btn-primary" href="/">
          홈으로 가기
        </Link>
      </div>
    </div>
  )
}
