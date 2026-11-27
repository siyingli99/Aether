import { useEffect, useMemo, useState } from 'react'
import { FlaskConical, Play, RefreshCw } from 'lucide-react'
import { api } from './api'
import { TRIGGERS, type EditorState } from './scenario'
import type { Family } from './types'
import { Field, Section } from './ui'

interface Props {
  state: EditorState
  walker: string | null
  running: boolean
  start: (walker: string, parameter: string, values: number[], name: string) => Promise<void>
  openRun: (run: string) => void
}

const fmt = (v: number | null | undefined, d = 2) => v == null ? '–' : v.toFixed(d)

export default function Tests({ state, walker, running, start, openRun }: Props) {
  const [families, setFamilies] = useState<Family[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [w, setW] = useState<string>(walker ?? state.walkers[0]?.id ?? '')
  const [parameter, setParameter] = useState('arrival_ttc')
  const [values, setValues] = useState('0.5, 1.0, 1.5, 2.0, 3.0')
  const [name, setName] = useState('')

  const refresh = () => api.families().then(f => { setFamilies(f); if (!selected && f[0]) setSelected(f[0].job.id) }).catch(() => {})
  useEffect(() => { void refresh() }, [])
  useEffect(() => { if (walker) setW(walker) }, [walker])
  useEffect(() => {
    if (!families.some(f => f.status === 'running') && !running) return
    const t = setInterval(refresh, 3000)
    return () => clearInterval(t)
  }, [families, running])

  const parsed = values.split(/[\s,;]+/).map(Number).filter(v => Number.isFinite(v))
  const fam = families.find(f => f.job.id === selected) ?? null
  const unit = TRIGGERS.find(t => t.id === (fam?.parameter ?? parameter))?.unit ?? ''

  return (
    <div className="tests">
      <aside className="tests-side">
        <Section title="New safety-boundary family">
          <p className="muted small">Sweeps one hazard parameter of an inserted pedestrian on the current scenario
            ({state.sceneId}, planner <b>{state.agent}</b>). Every value is a full closed-loop run; the boundary is the
            smallest value from which the planner is collision-free for all larger values.</p>
          <Field label="Pedestrian">
            <select value={w} onChange={e => setW(e.target.value)}>
              {state.walkers.length === 0 && <option value="">— add a pedestrian on the map first —</option>}
              {state.walkers.map(x => <option key={x.id} value={x.id}>{x.id} · crosses at {x.at.toFixed(0)} m from the {x.side}</option>)}
            </select></Field>
          <Field label="Swept parameter">
            <select value={parameter} onChange={e => setParameter(e.target.value)}>
              {TRIGGERS.filter(t => t.id !== 'start').map(t => <option key={t.id} value={t.id}>{t.label} ({t.unit}) — {t.hint}</option>)}
            </select></Field>
          <Field label="Values" hint={`${parsed.length} runs`}><input value={values} onChange={e => setValues(e.target.value)} /></Field>
          <Field label="Name"><input value={name} placeholder={`${state.sceneId}-${state.agent}`} onChange={e => setName(e.target.value)} /></Field>
          <button className="primary" disabled={!w || !parsed.length || running}
                  onClick={() => start(w, parameter, parsed, name || `${state.sceneId}-${state.agent}`)}><Play size={15} />Run family</button>
        </Section>
        <section className="section">
          <header><h3>Families</h3><button className="icon" onClick={refresh} title="Refresh"><RefreshCw size={14} /></button></header>
          <div className="family-list">
            {families.map(f => (
              <button key={f.job.id} className={f.job.id === selected ? 'active' : ''} onClick={() => setSelected(f.job.id)}>
                <FlaskConical size={14} /><span><b>{f.name}</b><em>{f.agent} · {f.runs.length}/{f.values.length} runs · {f.status}</em></span>
                <i className="score">{f.summary?.boundary != null ? `${f.summary.boundary} ${TRIGGERS.find(t => t.id === f.parameter)?.unit}` : f.status === 'done' ? 'none' : '…'}</i>
              </button>))}
            {!families.length && <p className="muted small pad">No families yet.</p>}
          </div>
        </section>
      </aside>
      {fam ? <main className="tests-main">
        <header className="tests-head">
          <div><h2>{fam.name}</h2>
            <p className="muted">{fam.scene} · {fam.agent} · pedestrian <b>{fam.walker}</b> · sweep of <b>{TRIGGERS.find(t => t.id === fam.parameter)?.label}</b>
              {fam.status === 'running' && <> · running {fam.parameter} = {fam.current}</>}</p></div>
        </header>
        <div className="metric-row">
          <div className="metric plain"><span>Safety boundary</span><b>{fam.summary?.boundary != null ? `${fam.summary.boundary} ${unit}` : 'none'}</b><em>safe from here up</em></div>
          <div className="metric plain"><span>Safe AUC</span><b>{fmt(fam.summary?.safe_auc)}</b><em>share of the range without collision</em></div>
          <div className="metric plain"><span>Mean driving score</span><b>{fmt(fam.summary?.mean_ds)}</b><em>Bench2Drive-style</em></div>
          <div className="metric plain"><span>Closest gap</span><b>{fmt(fam.summary?.min_gap)}</b><em>m, over safe runs</em></div>
        </div>
        <BoundaryChart fam={fam} unit={unit} />
        <table className="events family-table">
          <thead><tr><th>{fam.parameter} ({unit})</th><th>Outcome</th><th>Min ped. gap (m)</th><th>Driving score</th><th>PDM score</th><th>Ended by</th><th /></tr></thead>
          <tbody>{fam.runs.map(r => (
            <tr key={r.run}>
              <td>{r.value}</td>
              <td><span className={`badge ${r.safe ? 'succeeded' : 'failed'}`}>{r.safe ? 'safe' : 'collision'}</span></td>
              <td>{fmt(r.metrics.min_pedestrian_distance_m)}</td><td>{fmt(r.metrics.driving_score, 3)}</td>
              <td>{fmt(r.metrics.score, 3)}</td><td>{r.metrics.terminated_by ?? '–'}</td>
              <td><button className="link" onClick={() => openRun(r.run)}>open run →</button></td>
            </tr>))}
          </tbody>
        </table>
      </main> : <div className="empty"><FlaskConical size={28} /><p>Add a pedestrian on the map, then run a family here.</p></div>}
    </div>
  )
}

function BoundaryChart({ fam, unit }: { fam: Family; unit: string }) {
  const W = 760, H = 250, L = 56, R = 56, T = 18, B = 40
  const xs = fam.values
  const lo = Math.min(...xs), hi = Math.max(...xs)
  const x = (v: number) => L + (hi > lo ? (v - lo) / (hi - lo) : 0.5) * (W - L - R)
  const gaps = fam.runs.map(r => r.metrics.min_pedestrian_distance_m ?? 0)
  const gmax = Math.max(3, ...gaps) * 1.1
  const yg = (g: number) => T + (1 - g / gmax) * (H - T - B)
  const yd = (d: number) => T + (1 - d) * (H - T - B)
  const runs = useMemo(() => [...fam.runs].sort((a, b) => a.value - b.value), [fam.runs])
  const boundary = fam.summary?.boundary
  return (
    <svg className="boundary-chart" viewBox={`0 0 ${W} ${H}`}>
      {boundary != null && <rect x={x(boundary)} y={T} width={W - R - x(boundary)} height={H - T - B} fill="rgba(52,211,153,.08)" />}
      {[0, 0.25, 0.5, 0.75, 1].map(f => <line key={f} x1={L} x2={W - R} y1={T + f * (H - T - B)} y2={T + f * (H - T - B)} stroke="#222836" />)}
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="#5c6578" />
      {xs.map(v => <g key={v}><line x1={x(v)} x2={x(v)} y1={H - B} y2={H - B + 4} stroke="#5c6578" />
        <text x={x(v)} y={H - B + 17} fill="#8590a3" fontSize="11" textAnchor="middle">{v}</text></g>)}
      <text x={(L + W - R) / 2} y={H - 6} fill="#8590a3" fontSize="11" textAnchor="middle">{fam.parameter} ({unit})</text>
      <text x={14} y={T + 4} fill="#fb923c" fontSize="11">gap m</text>
      <text x={W - 12} y={T + 4} fill="#38bdf8" fontSize="11" textAnchor="end">DS</text>
      {[0, gmax / 2, gmax].map(g => <text key={g} x={L - 8} y={yg(g) + 4} fill="#8590a3" fontSize="10" textAnchor="end">{g.toFixed(1)}</text>)}
      {[0, 0.5, 1].map(d => <text key={d} x={W - R + 8} y={yd(d) + 4} fill="#8590a3" fontSize="10">{d}</text>)}
      {runs.length > 1 && <polyline fill="none" stroke="#38bdf8" strokeWidth="2" strokeDasharray="5 4"
        points={runs.map(r => `${x(r.value)},${yd(r.metrics.driving_score ?? r.metrics.score)}`).join(' ')} />}
      {runs.length > 1 && <polyline fill="none" stroke="#fb923c" strokeWidth="2"
        points={runs.map(r => `${x(r.value)},${yg(r.metrics.min_pedestrian_distance_m ?? 0)}`).join(' ')} />}
      {runs.map(r => r.safe
        ? <circle key={r.run} cx={x(r.value)} cy={yg(r.metrics.min_pedestrian_distance_m ?? 0)} r="6" fill="#34d399" stroke="#0b0d12" />
        : <g key={r.run} stroke="#f87171" strokeWidth="3"><line x1={x(r.value) - 6} x2={x(r.value) + 6} y1={yg(0) - 6} y2={yg(0) + 6} />
            <line x1={x(r.value) - 6} x2={x(r.value) + 6} y1={yg(0) + 6} y2={yg(0) - 6} /></g>)}
      {boundary != null && <g><line x1={x(boundary)} x2={x(boundary)} y1={T} y2={H - B} stroke="#34d399" strokeDasharray="3 3" />
        <text x={x(boundary) + 6} y={T + 12} fill="#34d399" fontSize="11">boundary {boundary} {unit}</text></g>}
    </svg>
  )
}
