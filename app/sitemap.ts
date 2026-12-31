import { MetadataRoute } from 'next'
import { allBlogs } from '@/lib/content'
import siteMetadata from '@/data/siteMetadata'

export const dynamic = 'force-static'

export default function sitemap(): MetadataRoute.Sitemap {
  const siteUrl = siteMetadata.siteUrl
  const posts = allBlogs.filter((post) => !post.draft)
  const changedAt = (post: (typeof posts)[number]) => post.lastmod || post.date

  // 사이트맵의 주소는 한글을 퍼센트 인코딩으로 적는다
  const blogRoutes = posts.map((post) => ({
    url: encodeURI(`${siteUrl}/${post.path}`),
    lastModified: changedAt(post),
  }))

  // 글 목록이 있는 화면은 글이 바뀔 때 함께 바뀐다. 배포한 날짜는 적지 않는다
  const latest = posts.map(changedAt).sort().at(-1)
  const listRoutes = ['', 'blog', 'tags'].map((route) => ({
    url: `${siteUrl}/${route}`,
    lastModified: latest,
  }))

  return [...listRoutes, { url: `${siteUrl}/about` }, ...blogRoutes]
}
