import siteMetadata from '@/data/siteMetadata'
import { genPageMetadata } from 'app/seo'
import { Icon } from '@/css/ui-system/icons'

export const metadata = genPageMetadata({
  title: 'About',
  description: '/steps — 데이터·AI 엔지니어',
})

const WRITES: [string, string][] = [
  [
    '기술',
    '실무와 공부의 기록 — RNN부터 GPT까지의 딥러닝 구조, 이상탐지·시계열 방법론, React2Shell 보안 사고 대응, 서버·인프라 이슈, AI를 실제로 써본 경험까지.',
  ],
  ['일상', '보홀 스쿠버 다이빙, 홋카이도 겨울 여행처럼 직접 걷고 겪은 것들.'],
]

const NOW: [string, string][] = [
  ['업무', '사내 LLM 서비스와 RAG 인프라 구축. IaC로 배포 자동화.'],
  ['관심', '시계열 예측의 본질적 어려움, 파운데이션 모델의 양면성.'],
  ['취미', '스쿠버 다이빙과 여행. 다음 목적지를 고르는 중.'],
]

export default function AboutPage() {
  return (
    <div className="app-main region" data-sample>
      <div className="page-head">
        <h1 className="page-title">안녕하세요, /steps입니다.</h1>
      </div>
      <p className="pick-text">
        데이터·AI 엔지니어. RAG·LLM 인프라와 시계열 예측, 그리고 개발하며 겪은 것들을 기록합니다.
        데이터로 세상을 읽고, 여행으로 세상을 걷고, 새 기술로 내일을 상상합니다.
      </p>
      <div className="about-links">
        <a
          className="btn btn-secondary"
          href={siteMetadata.github}
          target="_blank"
          rel="noreferrer"
        >
          GitHub <Icon name="external-link" />
        </a>
        <a className="btn btn-secondary" href={`mailto:${siteMetadata.email}`}>
          <Icon name="mail" /> 이메일
        </a>
      </div>

      <section className="card">
        <h2 className="card-title">무엇을 씁니다</h2>
        <Rows rows={WRITES} />
      </section>
      <section className="card">
        <h2 className="card-title">요즘</h2>
        <Rows rows={NOW} />
      </section>
    </div>
  )
}

function Rows({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="about-rows">
      {rows.map(([name, text]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{text}</dd>
        </div>
      ))}
    </dl>
  )
}
