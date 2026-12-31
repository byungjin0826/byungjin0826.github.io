import Link from './Link'

export default function Logo() {
  return (
    <Link className="topbar-logo steps-logo" href="/" aria-label="/steps 홈">
      <span>
        /steps
        <span className="steps-cursor" />
      </span>
    </Link>
  )
}
