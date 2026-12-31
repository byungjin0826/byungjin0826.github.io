import { ReactNode } from 'react'
import PostBrowser from '@/components/PostBrowser'
import PostList from '@/components/PostList'
import type { Blog, CoreContent } from '@/lib/content-types'
import { toItem } from '@/lib/posts'

interface Props {
  posts: CoreContent<Blog>[]
  title: string
  back?: ReactNode
  /** 분류와 검색어로 거르는 칸을 보인다 */
  filter?: boolean
}

export default function ListLayoutWithTags({ posts, title, back, filter = false }: Props) {
  const items = posts.map(toItem)
  return (
    <div className="app-main region">
      {back}
      <div className="page-head">
        <h1 className="page-title">{title}</h1>
        {!filter && <span className="page-count">{items.length}편</span>}
      </div>
      {filter ? <PostBrowser posts={items} /> : <PostList posts={items} />}
    </div>
  )
}
