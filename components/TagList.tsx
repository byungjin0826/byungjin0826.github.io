import Link from './Link'
import type { TagCount } from '@/lib/posts'

export default function TagList({ tags }: { tags: TagCount[] }) {
  return (
    <ul className="chip-list">
      {tags.map((t) => (
        <li key={t.slug}>
          <Link className="chip" href={`/tags/${t.slug}`}>
            {t.name}
            {t.count > 1 && ` ${t.count}`}
          </Link>
        </li>
      ))}
    </ul>
  )
}
