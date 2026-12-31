import { dayLabel } from '@/lib/posts'

interface Props {
  category: string
  date: string
  minutes: number
}

export default function PostMeta({ category, date, minutes }: Props) {
  return (
    <span className="meta-line">
      <span className="badge">{category}</span>
      <time dateTime={date.slice(0, 10)}>{dayLabel(date)}</time>
      <span>{minutes}분 읽기</span>
    </span>
  )
}
