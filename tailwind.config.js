// @ts-check
/* 화면은 공통 디자인의 클래스로 만든다. Tailwind 는 글쓰기 앱(blog-writer)의 미리보기가 쓰는 네 클래스만 만든다.
   components.css 의 .list-item 같은 이름이 Tailwind 클래스와 겹치므로 화면 파일을 훑지 않는다 */

/** @type {import("tailwindcss/types").Config } */
module.exports = {
  content: [{ raw: '' }],
  safelist: ['bg-page', 'text-ink', 'font-sans', 'max-w-prose'],
  darkMode: 'class',
  corePlugins: { preflight: false },
  theme: {
    extend: {
      colors: { page: 'var(--color-bg-page)', ink: 'var(--color-text-default)' },
      fontFamily: { sans: ['var(--font-family-sans)'] },
      maxWidth: { prose: 'var(--size-measure-text)' },
    },
  },
}
