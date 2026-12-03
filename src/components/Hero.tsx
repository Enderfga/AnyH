import './Hero.css';

type Author = { name: string; corresponding?: boolean; url?: string };
type Props = { subtitle: string; authors: Author[]; affiliation: string; paperUrl?: string; codeUrl?: string };

function Icon({ kind }: { kind: 'paper' | 'code' | 'results' }) {
  if (kind === 'paper') return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" /><path d="M14 3v5h5M9 13h6M9 17h6" /></svg>;
  if (kind === 'code') return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><path d="m8 7-5 5 5 5M16 7l5 5-5 5M14 4l-4 16" /></svg>;
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2" /></svg>;
}

export default function Hero({ subtitle, authors, affiliation, paperUrl, codeUrl }: Props) {
  return <div className="hero-copy">
    <h1 id="hero-title">Any<span className="h1-h">H</span></h1>
    <p className="hero-sub">{subtitle}</p>
    <p className="hero-team">{authors.map((a, i) => <span key={a.name}>{i > 0 && <i className="sep">·</i>}{a.url ? <a href={a.url}>{a.name}</a> : a.name}{a.corresponding && <sup>✉</sup>}</span>)}</p>
    <p className="hero-aff">{affiliation}</p>
    <div className="hero-btns">
      {paperUrl ? <a className="hbtn hbtn-solid" href={paperUrl} target="_blank" rel="noreferrer"><Icon kind="paper" />Paper</a>
        : <span className="hbtn hbtn-line hbtn-off"><Icon kind="paper" />Paper <small>soon</small></span>}
      {codeUrl && <a className={`hbtn ${paperUrl ? 'hbtn-line' : 'hbtn-solid'}`} href={codeUrl} target="_blank" rel="noreferrer"><Icon kind="code" />Code</a>}
      <a className="hbtn hbtn-line" href="#results"><Icon kind="results" />Results</a>
    </div>
  </div>;
}
