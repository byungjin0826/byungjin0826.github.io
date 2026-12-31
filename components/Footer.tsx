import siteMetadata from '@/data/siteMetadata'

export default function Footer() {
  return (
    <footer className="blog-foot">
      <div className="blog-foot-in">
        <span>
          © {new Date().getFullYear()} {siteMetadata.title}
        </span>
        <span className="foot-links">
          <a className="link" href={siteMetadata.github} target="_blank" rel="noreferrer">
            GitHub
          </a>
          <a className="link" href={`mailto:${siteMetadata.email}`}>
            이메일
          </a>
          <a className="link" href="/feed.xml">
            RSS
          </a>
        </span>
      </div>
    </footer>
  )
}
