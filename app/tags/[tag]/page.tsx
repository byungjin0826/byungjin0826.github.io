import { slug } from 'github-slugger'
import { allCoreContent, sortPosts, allBlogs } from '@/lib/content'
import siteMetadata from '@/data/siteMetadata'
import ListLayout from '@/layouts/ListLayoutWithTags'
import tagData from 'app/tag-data.json'
import { genPageMetadata } from 'app/seo'
import { Metadata } from 'next'
import Link from '@/components/Link'
import { Icon } from '@/css/ui-system/icons'

const CATEGORY_NAMES: Record<string, string> = { tech: '기술', daily: '일상' }

export async function generateMetadata({
  params,
}: {
  params: Promise<{ tag: string }>
}): Promise<Metadata> {
  const { tag: rawTag } = await params
  const tag = decodeURI(rawTag)
  return genPageMetadata({
    title: tag,
    description: `${siteMetadata.title} ${tag} tagged content`,
    alternates: {
      canonical: './',
      types: {
        'application/rss+xml': `${siteMetadata.siteUrl}/tags/${tag}/feed.xml`,
      },
    },
  })
}

export const generateStaticParams = async () => {
  const tagCounts = tagData as Record<string, number>
  const tagKeys = Object.keys(tagCounts)
  const paths = tagKeys.map((tag) => ({
    tag: encodeURI(tag),
  }))
  return paths
}

export default async function TagPage({ params }: { params: Promise<{ tag: string }> }) {
  const { tag: rawTag } = await params
  const tag = decodeURI(rawTag)
  const posts = allCoreContent(
    sortPosts(allBlogs.filter((post) => post.tags?.some((t) => slug(t) === tag)))
  )
  // 주소에는 slug 를 쓰고, 화면에는 글에 적은 이름을 보인다
  const name = posts[0]?.tags.find((t) => slug(t) === tag) ?? tag
  return (
    <ListLayout
      posts={posts}
      title={CATEGORY_NAMES[tag] ?? name}
      back={
        <Link className="btn btn-text btn-sm is-neutral post-back" href="/tags">
          <Icon name="arrow-left" />
          모든 태그
        </Link>
      }
    />
  )
}
