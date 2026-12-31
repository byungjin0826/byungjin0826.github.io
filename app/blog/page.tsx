import ListLayout from '@/layouts/ListLayoutWithTags'
import { allCoreContent, sortPosts, allBlogs } from '@/lib/content'
import { genPageMetadata } from 'app/seo'

export const metadata = genPageMetadata({ title: 'Blog' })

export default function BlogPage() {
  return <ListLayout posts={allCoreContent(sortPosts(allBlogs))} title="전체 글" filter />
}
