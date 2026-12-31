/* 목록 화면에 넘기는 가벼운 글 정보와 태그 묶음 */
import { slug } from 'github-slugger'
import type { Blog, CoreContent } from './content-types'

export const CATEGORIES = ['전체', '기술', '일상'] as const
const CATEGORY_TAGS = ['tech', 'daily']

export interface PostItem {
  path: string
  title: string
  summary: string
  date: string
  minutes: number
  category: string
  tags: string[]
  thumb?: string
}

/** 태그(tech, daily)로 분류를 정한다 */
export const postCategory = (tags: string[] = []) =>
  tags.includes('tech') ? '기술' : tags.includes('daily') ? '일상' : '기타'

/** 분류로 쓰는 태그를 뺀 나머지 */
export const topicTags = (tags: string[] = []) => tags.filter((t) => !CATEGORY_TAGS.includes(t))

export const readingMinutes = (r?: { minutes?: number }) => Math.max(1, Math.round(r?.minutes ?? 0))

/** "2026. 6. 14." — 빌드한 곳의 시간대와 상관없이 같은 날짜가 나온다 */
export function dayLabel(date: string) {
  const d = new Date(date)
  return `${d.getUTCFullYear()}. ${d.getUTCMonth() + 1}. ${d.getUTCDate()}.`
}

export const toItem = (p: CoreContent<Blog>): PostItem => ({
  path: p.path,
  title: p.title,
  summary: p.summary && p.summary !== p.title ? p.summary : '',
  date: p.date,
  minutes: readingMinutes(p.readingTime),
  category: postCategory(p.tags),
  tags: topicTags(p.tags),
  thumb: p.thumb,
})

export interface TagCount {
  slug: string
  name: string
  count: number
}

/** 분류 태그를 뺀 태그를 글이 많은 순서로 센다 */
export function countTags(posts: { tags: string[] }[]): TagCount[] {
  const found = new Map<string, TagCount>()
  for (const p of posts)
    for (const name of topicTags(p.tags)) {
      const key = slug(name)
      const t = found.get(key) ?? { slug: key, name, count: 0 }
      t.count += 1
      found.set(key, t)
    }
  return [...found.values()].sort((a, b) => b.count - a.count)
}
