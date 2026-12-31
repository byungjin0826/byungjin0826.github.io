import { ReactNode } from 'react'
import { slug } from 'github-slugger'
import type { CoreContent, Blog, Authors } from '@/lib/content-types'
import Comments from '@/components/Comments'
import Link from '@/components/Link'
import PostMeta from '@/components/PostMeta'
import ScrollTop from '@/components/ScrollTop'
import TagList from '@/components/TagList'
import Toc from '@/components/Toc'
import { Icon } from '@/css/ui-system/icons'
import siteMetadata from '@/data/siteMetadata'
import { postCategory, readingMinutes, topicTags } from '@/lib/posts'

interface Near {
  path: string
  title: string
}
interface LayoutProps {
  content: CoreContent<Blog>
  authorDetails: CoreContent<Authors>[]
  next?: Near
  prev?: Near
  children: ReactNode
}

/* 글쓰기 앱(blog-writer)이 이 화면을 그대로 그려 미리보기로 쓴다.
   앱은 .ds-container 바로 아래의 링크와 .fixed, .prose 다음 요소를 가리므로 세 이름을 바꾸지 않는다 */
export default function PostLayout({ content, next, prev, children }: LayoutProps) {
  const { date, title, tags, summary, toc = [], slug: postSlug } = content
  const topics = topicTags(tags).map((name) => ({ name, slug: slug(name), count: 1 }))
  const near = [
    { label: '이전 글', post: prev },
    { label: '다음 글', post: next },
  ].filter((n) => n.post?.path)
  const showToc = toc.length > 1
  const comments = siteMetadata.comments?.giscusConfig?.repo

  return (
    <div className="app-main region blog-main">
      <div className="post-grid">
        <article className="post max-w-prose">
          <header className="post-head ds-container">
            <ScrollTop />
            <Link className="btn btn-text btn-sm is-neutral post-back" href="/">
              <Icon name="arrow-left" />글 목록
            </Link>
            <PostMeta
              category={postCategory(tags)}
              date={date}
              minutes={readingMinutes(content.readingTime)}
            />
            <h1 className="post-title">{title}</h1>
            {summary && summary !== title && <p className="post-summary">{summary}</p>}
            {topics.length > 0 && (
              <div className="post-tags">
                <TagList tags={topics} />
              </div>
            )}
          </header>

          {showToc && (
            <details className="disclosure fold toc-fold">
              <summary>
                목차 <Icon name="chevron-down" />
              </summary>
              <Toc items={toc} />
            </details>
          )}
          <hr className="divider" />

          <div className="richtext post-body prose">{children}</div>

          <hr className="divider" />
          <nav className="post-next" aria-label="다른 글">
            {near.map(({ label, post }) => (
              <div className="card" key={label}>
                <p className="card-meta">{label}</p>
                <p className="card-title">
                  <Link className="card-link" href={`/${post!.path}`}>
                    {post!.title}
                  </Link>
                </p>
              </div>
            ))}
          </nav>
          {comments && (
            <div id="comment">
              <Comments slug={postSlug} />
            </div>
          )}
        </article>

        {showToc && (
          <nav className="toc-side" aria-label="목차">
            <p className="section-label">목차</p>
            <Toc items={toc} />
          </nav>
        )}
      </div>
    </div>
  )
}
