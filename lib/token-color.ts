import fs from 'node:fs'
import path from 'node:path'

const css = fs.readFileSync(path.join(process.cwd(), 'css/ui-system/tokens.css'), 'utf8')

/** 브라우저 창과 아이콘의 색은 CSS 변수를 읽지 못하므로, 빌드할 때 토큰에서 값을 꺼낸다. 서버 컴포넌트에서만 쓴다 */
export function tokenColor(name: string) {
  const value = css.match(new RegExp(`--${name}:\\s*(#[0-9a-f]{6})`, 'i'))?.[1]
  if (!value) throw new Error(`tokens.css 에 --${name} 이 없다`)
  return value
}
