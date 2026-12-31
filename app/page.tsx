import { sortPosts, allCoreContent, allBlogs } from '@/lib/content'
import { countTags, toItem } from '@/lib/posts'
import Main from './Main'

export default function Page() {
  const posts = allCoreContent(sortPosts(allBlogs))
  return <Main posts={posts.map(toItem)} tags={countTags(posts)} />
}
