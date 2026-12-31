import Link from '@/components/Link'
import PostBrowser from '@/components/PostBrowser'
import PostMeta from '@/components/PostMeta'
import TagList from '@/components/TagList'
import { Icon } from '@/css/ui-system/icons'
import siteMetadata from '@/data/siteMetadata'
import type { PostItem, TagCount } from '@/lib/posts'

export default function Main({ posts, tags }: { posts: PostItem[]; tags: TagCount[] }) {
  const latest = posts[0]
  const many = tags.filter((t) => t.count > 1)
  const single = tags.filter((t) => t.count === 1)

  return (
    <div className="app-main region blog-main">
      <h1 className="sr-only">{siteMetadata.title}</h1>
      <div className="home-grid">
        <div className="home-posts">
          {latest && (
            <article className="card">
              <PostMeta {...latest} />
              <h2 className="pick-title">
                <Link className="card-link" href={`/${latest.path}`}>
                  {latest.title}
                </Link>
              </h2>
              {latest.summary && <p className="pick-text">{latest.summary}</p>}
              <span className="pick-more">
                최근 글 읽기 <Icon name="arrow-right" />
              </span>
            </article>
          )}
          <PostBrowser posts={posts} skipFirst />
        </div>
        <aside className="home-side" aria-label="태그">
          <section className="card">
            <h2 className="card-title">태그</h2>
            {many.length > 0 && <TagList tags={many} />}
            {single.length > 0 && (
              <details className="disclosure fold">
                <summary>
                  글이 하나인 태그 {single.length}개 <Icon name="chevron-down" />
                </summary>
                <TagList tags={single} />
              </details>
            )}
          </section>
        </aside>
      </div>
    </div>
  )
}
