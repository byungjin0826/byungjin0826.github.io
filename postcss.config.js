// 글쓰기 앱(blog-writer)은 Tailwind CLI 로 미리보기 CSS 를 만든다. CLI 는 @import 를 스스로 풀지 않으므로 그때만 합친다.
// Next 는 @import 를 직접 처리하고, 여기서 합치면 글꼴 주소가 어긋난다
const isTailwindCli = /tailwindcss/.test(process.argv[1] ?? '')

module.exports = {
  plugins: {
    ...(isTailwindCli && { 'postcss-import': {} }),
    tailwindcss: {},
    autoprefixer: {},
  },
}
