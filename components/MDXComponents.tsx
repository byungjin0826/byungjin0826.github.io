import TOCInline from 'pliny/ui/TOCInline.js'
import BlogNewsletterForm from 'pliny/ui/BlogNewsletterForm.js'
import type { MDXComponents } from 'mdx/types'
import Image from './Image'
import CustomLink from './Link'
import Pre from './Pre'
import Callout from './Callout'

export const components: MDXComponents = {
  Image,
  TOCInline,
  a: CustomLink,
  pre: Pre,
  // 글쓰기 앱(blog-writer)의 시험이 속성 없는 표를 기대한다. 옆으로 미는 일은 .richtext table 이 맡는다
  table: ({ children }) => <table>{children}</table>,
  BlogNewsletterForm,
  Callout,
}
