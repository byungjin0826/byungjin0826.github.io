import Logo from './Logo'
import SearchDialog from './SearchDialog'
import ThemeSwitch from './ThemeSwitch'

export default function Header() {
  return (
    <div className="blog-bar">
      <header className="topbar">
        <Logo />
        <span className="topbar-spacer" />
        <span className="blog-tools">
          <SearchDialog />
          <ThemeSwitch />
        </span>
      </header>
    </div>
  )
}
