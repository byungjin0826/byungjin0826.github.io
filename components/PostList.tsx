/* eslint-disable @next/next/no-img-element */
import Link from './Link'
import PostMeta from './PostMeta'
import type { PostItem } from '@/lib/posts'

export default function PostList({ posts }: { posts: PostItem[] }) {
  return (
    <ul className="list post-list">
      {posts.map((p) => (
        <li className="list-item" key={p.path}>
          <Link className="list-row post-row" href={`/${p.path}`}>
            <span className="list-text">
              <PostMeta {...p} />
              <span className="list-title">{p.title}</span>
              {p.summary && <span className="list-sub">{p.summary}</span>}
            </span>
            {p.thumb && <img className="post-thumb" src={p.thumb} alt="" loading="lazy" />}
          </Link>
        </li>
      ))}
    </ul>
  )
}
