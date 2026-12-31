import TagList from '@/components/TagList'
import { allBlogs, sortPosts } from '@/lib/content'
import { countTags } from '@/lib/posts'
import { genPageMetadata } from 'app/seo'

export const metadata = genPageMetadata({ title: 'Tags', description: '태그로 글 둘러보기' })

export default function Page() {
  const tags = countTags(sortPosts(allBlogs))
  return (
    <div className="app-main region">
      <div className="page-head">
        <h1 className="page-title">태그</h1>
        <span className="page-count">{tags.length}개</span>
      </div>
      <TagList tags={tags} />
    </div>
  )
}
