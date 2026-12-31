import { Metadata } from 'next'
import siteMetadata from '@/data/siteMetadata'
import ListLayout from '@/layouts/ListLayoutWithTags'
import { allCoreContent, sortPosts, allBlogs } from '@/lib/content'

const POSTS_PER_PAGE = 5

// 쪽 주소는 모두 /blog 와 같은 목록이므로 /blog 를 대표 주소로 알린다
export const metadata: Metadata = {
  alternates: {
    canonical: '/blog',
    types: { 'application/rss+xml': `${siteMetadata.siteUrl}/feed.xml` },
  },
}

// 목록은 한 화면에 모두 보인다. 이미 검색에 잡힌 쪽 주소가 끊기지 않도록 주소만 남긴다
export const generateStaticParams = async () => {
  const totalPages = Math.ceil(allBlogs.length / POSTS_PER_PAGE)
  return Array.from({ length: totalPages }, (_, i) => ({ page: (i + 1).toString() }))
}

export default function Page() {
  return <ListLayout posts={allCoreContent(sortPosts(allBlogs))} title="전체 글" filter />
}
