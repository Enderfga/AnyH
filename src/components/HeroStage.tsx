import { useEffect, useRef } from 'react';
import './HeroStage.css';

/* One clock drives both panels. Deployment time s runs 0..130 control steps:
   the belt speeds up over s = 18..56, the inference delay rises over s ≈ 72..104.
   A fast belt lowers the reactivity ceiling h_max(s); a high delay raises the stall-free
   floor h_min(s) = 2L + m. AnyH commands a new horizon at every replan and stays between them. */
const NSTEP = 130, SWEEP = 12, HOLD = 2.2;            // seconds for one pass, then a short hold
const sig = (x: number) => 1 / (1 + Math.exp(-x));
const ceilH = (s: number) => 40 - 26 * sig((s - 30) / 2.6) * sig((62 - s) / 1.8);
const floorH = (s: number) => 6 + 9 * sig((s - 72) / 1.8) * sig((104 - s) / 2.6);
const beltFast = (s: number) => sig((s - 18) / 1.6) * sig((56 - s) / 1.6);
const CHUNKS = [20, 14, 12, 12, 14, 18, 22, 18];
const SEGS = CHUNKS.reduce<{ s0: number; h: number }[]>((a, h) => [...a, { s0: a.length ? a[a.length - 1].s0 + a[a.length - 1].h : 0, h }], []);
const segAt = (s: number) => SEGS.find(g => s < g.s0 + g.h) ?? SEGS[SEGS.length - 1];

/* ── chart geometry ── */
const CW = 1160, CHH = 452;
const TX0 = 112, TX1 = 1128, YT = 58, YB = 292;
const X = (s: number) => TX0 + (TX1 - TX0) * s / NSTEP;
const Y = (h: number) => YB - (Math.log2(h) - Math.log2(5)) / (Math.log2(52) - Math.log2(5)) * (YB - YT);
const fine = Array.from({ length: 2601 }, (_, i) => i * NSTEP / 2600);
const violation = (h: number) => {
  const bad = fine.filter(s => !(floorH(s) <= h && h <= ceilH(s)));
  return { start: bad[0], centre: (bad[0] + bad[bad.length - 1]) / 2 };
};
const V8 = violation(8), V32 = violation(32);
const steps = Array.from({ length: NSTEP + 1 }, (_, s) => s);
const TOP = steps.map(s => `${X(s).toFixed(1)} ${Y(ceilH(s)).toFixed(1)}`);
const BOT = steps.map(s => `${X(s).toFixed(1)} ${Y(floorH(s)).toFixed(1)}`);
const DIAL = 'M ' + SEGS.map(({ s0, h }) => `${X(s0).toFixed(1)} ${Y(h).toFixed(1)} L ${X(s0 + h).toFixed(1)} ${Y(h).toFixed(1)}`).join(' L ');
const CY0 = 382, CHT = 46;

/* ── scene geometry: an oblique view, depth vector (DX, DY) ── */
const SW = 520, SH = 452;
const FLOOR = 356, STRIP = 378;                        // floor line; status strip below it
const DX = 16, DY = -14;
const BX0 = 18, BX1 = 382, BTOP = 284, RAIL = 20;      // belt: front edge of the surface, rail height
const SHOULDER = { x: 452, y: 182 }, L1 = 150, L2 = 132, HAND = 60;
const HOVER = { x: 232, y: 176 }, PICK_Y = 240;        // fingertip
const BOXES = [{ w: 46, h: 30 }, { w: 38, h: 26 }, { w: 52, h: 34 }, { w: 40, h: 28 }, { w: 44, h: 32 }];
const SPACING = 92, LOOP = BOXES.length * SPACING;
const BOX_Y = BTOP - 5, BDX = 10, BDY = -9;           // box base line and its own depth
const RIB = 20;                                        // rib spacing on the belt; divides LOOP

/* Belt travel as a function of time within one loop, scaled so one loop moves the belt a whole
   number of parcel spacings: the animation (and a recorded GIF) loops without a jump. */
const PERIOD = SWEEP + HOLD;
const BELT_TABLE = (() => {
  const n = 1400, dt = PERIOD / n, cum = [0];
  for (let i = 1; i <= n; i++) {
    const t = (i - 0.5) * dt, sNow = Math.min(NSTEP, t / SWEEP * NSTEP);
    cum.push(cum[i - 1] + (44 + 118 * beltFast(sNow)) * dt);
  }
  const k = Math.max(1, Math.round(cum[n] / LOOP)), scale = k * LOOP / cum[n];
  return cum.map(c => c * scale);
})();
const beltAt = (t: number) => {
  const x = Math.max(0, Math.min(1, t / PERIOD)) * (BELT_TABLE.length - 1), i = Math.floor(x), f = x - i;
  return i >= BELT_TABLE.length - 1 ? BELT_TABLE[BELT_TABLE.length - 1] : BELT_TABLE[i] * (1 - f) + BELT_TABLE[i + 1] * f;
};

function ik(wx: number, wy: number) {
  const dx = wx - SHOULDER.x, dy = wy - SHOULDER.y;
  const d = Math.min(Math.hypot(dx, dy), L1 + L2 - 1);
  const q2 = Math.acos(Math.max(-1, Math.min(1, (d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2))));
  const base = Math.atan2(dy, dx);
  const cands = [1, -1].map(sg => {
    const q1 = base - sg * Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2));
    return { ex: SHOULDER.x + L1 * Math.cos(q1), ey: SHOULDER.y + L1 * Math.sin(q1) };
  });
  return cands[0].ey < cands[1].ey ? cands[0] : cands[1];        // elbow up
}
const ease = (u: number) => u < 0 ? 0 : u > 1 ? 1 : u * u * (3 - 2 * u);
const deg = (x1: number, y1: number, x2: number, y2: number) => Math.atan2(y2 - y1, x2 - x1) * 180 / Math.PI;

/** Fingertip and grip for phase u of the current chunk: hover, reach down while following the belt, close, rise, open. */
function pose(u: number) {
  const down = u < 0.16 ? 0 : u < 0.46 ? ease((u - 0.16) / 0.3) : u < 0.58 ? 1 : u < 0.86 ? 1 - ease((u - 0.58) / 0.28) : 0;
  const follow = ease((u - 0.16) / 0.62) * 24;
  const grip = ease((u - 0.44) / 0.08) * (1 - ease((u - 0.8) / 0.1));
  return { x: HOVER.x + follow, y: HOVER.y + (PICK_Y - HOVER.y) * down, grip };
}

const M = ({ v, sub, arg }: { v: string; sub?: string; arg?: string }) =>
  <><tspan className="m">{v}</tspan>{sub && <tspan className="msub" dy="7">{sub}</tspan>}{arg && <tspan className="m-up" dy={sub ? -7 : 0}>{arg}</tspan>}</>;

function Box({ w, h }: { w: number; h: number }) {
  const y = BOX_Y;
  return <>
    <ellipse className="box-shadow" cx={w / 2 + 6} cy={y + 1} rx={w / 2 + 6} ry={4} />
    <polygon className="box-side" points={`${w},${y} ${w + BDX},${y + BDY} ${w + BDX},${y - h + BDY} ${w},${y - h}`} />
    <rect className="box-front" x={0} y={y - h} width={w} height={h} />
    <polygon className="box-top" points={`0,${y - h} ${w},${y - h} ${w + BDX},${y - h + BDY} ${BDX},${y - h + BDY}`} />
    <line className="box-tape" x1={w / 2} y1={y - h} x2={w / 2 + BDX} y2={y - h + BDY} />
    <line className="box-tape" x1={w / 2} y1={y - h} x2={w / 2} y2={y - h + 9} />
  </>;
}

function Conveyor() {
  const top = `${BX0},${BTOP} ${BX1},${BTOP} ${BX1 + DX},${BTOP + DY} ${BX0 + DX},${BTOP + DY}`;
  return <g className="conveyor">
    <ellipse className="soft-shadow" cx={(BX0 + BX1) / 2 + 8} cy={FLOOR + 1} rx={(BX1 - BX0) / 2 + 6} ry={7} filter="url(#blur)" />
    {[70, 330].map(x => <rect key={`b${x}`} className="leg leg-back" x={x + DX - 4} y={BTOP + RAIL + DY} width={8} height={FLOOR + DY - BTOP - RAIL - DY + 2} rx={2} />)}
    <polygon className="belt-top" points={top} />
    <clipPath id="belt-top-clip"><polygon points={top} /></clipPath>
    <g clipPath="url(#belt-top-clip)"><g data-texture>{Array.from({ length: 22 }, (_, i) => {
      const x = BX0 - RIB - 2 + i * RIB; return <line key={i} className="belt-rib" x1={x} y1={BTOP} x2={x + DX} y2={BTOP + DY} />;
    })}</g></g>
    <line className="belt-lip" x1={BX0 + DX} y1={BTOP + DY} x2={BX1 + DX} y2={BTOP + DY} />
    <polygon className="rail-end" points={`${BX1},${BTOP} ${BX1 + DX},${BTOP + DY} ${BX1 + DX},${BTOP + DY + RAIL} ${BX1},${BTOP + RAIL}`} />
    <rect className="rail" x={BX0} y={BTOP} width={BX1 - BX0} height={RAIL} rx={3} />
    <line className="rail-groove" x1={BX0 + 6} x2={BX1 - 6} y1={BTOP + RAIL / 2} y2={BTOP + RAIL / 2} />
    {[70, 330].map(x => <rect key={`f${x}`} className="leg" x={x - 5} y={BTOP + RAIL} width={10} height={FLOOR - BTOP - RAIL} rx={2} />)}
    {[70, 330].map(x => <rect key={`p${x}`} className="leg-foot" x={x - 12} y={FLOOR - 4} width={24} height={5} rx={2} />)}
    {[BX0 + 14, BX1 - 14].map(x => <g key={x} transform={`translate(${x} ${BTOP + RAIL / 2})`}><circle className="hub" r={6.5} /><g data-hub><line className="hub-spoke" x1={-4.5} x2={4.5} /><line className="hub-spoke" y1={-4.5} y2={4.5} /></g></g>)}
  </g>;
}

function Robot() {
  return <g className="robot">
    <ellipse className="soft-shadow" cx={SHOULDER.x} cy={FLOOR + 1} rx={56} ry={7} filter="url(#blur)" />
    <rect className="base-foot" x={SHOULDER.x - 42} y={FLOOR - 16} width={84} height={16} rx={7} />
    <rect className="col" x={SHOULDER.x - 25} y={SHOULDER.y} width={50} height={FLOOR - 16 - SHOULDER.y + 2} rx={14} />
    <rect className="band" x={SHOULDER.x - 26} y={FLOOR - 52} width={52} height={9} rx={2} />
    <g data-link1><rect className="link" x={-21} y={-21} width={L1 + 42} height={42} rx={21} /></g>
    <circle className="cap" cx={SHOULDER.x} cy={SHOULDER.y} r={23} /><circle className="cap-in" cx={SHOULDER.x} cy={SHOULDER.y} r={9} />
    <g data-link2><rect className="link" x={-18} y={-18} width={L2 + 36} height={36} rx={18} /></g>
    <g data-elbow><circle className="cap" r={20} /><circle className="cap-in" r={8} /></g>
    <g data-hand>
      <rect className="flange" x={-12} y={0} width={24} height={18} rx={3} />
      <rect className="hand" x={-31} y={16} width={62} height={22} rx={8} />
      <rect data-f1 className="finger" x={-24} y={36} width={10} height={24} rx={3} />
      <rect data-f2 className="finger" x={14} y={36} width={10} height={24} rx={3} />
    </g>
    <g data-wrist><circle className="ring" data-ring r={19} /><circle className="cap" r={15} /><circle className="cap-in" r={6} /></g>
  </g>;
}

export default function HeroStage() {
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = root.current!;
    const q = (s: string) => el.querySelector(s) as SVGElement;
    const set = (n: Element, a: Record<string, number | string>) => { for (const k in a) n.setAttribute(k, String(a[k])); };
    const chunks = [...el.querySelectorAll('[data-chunk]')];
    const fails = [...el.querySelectorAll('[data-fail]')];
    const parcels = [...el.querySelectorAll('[data-parcel]')];
    const texture = q('[data-texture]'), hubs = [...el.querySelectorAll('[data-hub]')];
    const clip = q('[data-clip]'), cursor = q('[data-cursor]'), dialLabel = q('[data-dial-label]');
    const link1 = q('[data-link1]'), link2 = q('[data-link2]'), elbow = q('[data-elbow]'), wrist = q('[data-wrist]'), hand = q('[data-hand]');
    const f1 = q('[data-f1]'), f2 = q('[data-f2]'), ring = q('[data-ring]');
    const stBelt = q('[data-st-belt]'), stDelay = q('[data-st-delay]'), stH = q('[data-st-h]');
    let lastSeg = -1;

    let last = performance.now(), t0 = last, raf = 0, visible = true;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const draw = (s: number, tLoop: number) => {
      // chart
      set(clip, { width: Math.max(0, X(s) - TX0 + 6) });
      set(cursor, { transform: `translate(${X(s) - TX0} 0)` });
      chunks.forEach((c, i) => { const g = SEGS[i]; c.setAttribute('class', `chunk ${s >= g.s0 + g.h ? 'past' : s >= g.s0 ? 'now' : 'next'}`); });
      fails.forEach(f => f.classList.toggle('on', s >= Number(f.getAttribute('data-fail'))));
      dialLabel.classList.toggle('on', s >= 113);
      // scene: the belt speed follows the phase
      const fast = beltFast(s), belt = beltAt(tLoop);
      set(texture, { transform: `translate(${(belt % RIB).toFixed(2)} 0)` });
      hubs.forEach(hb => hb.setAttribute('transform', `rotate(${((belt / LOOP) * 1080) % 360})`));
      parcels.forEach((p, i) => set(p, { transform: `translate(${(((belt + i * SPACING) % LOOP) + BX0 - 74).toFixed(1)} 0)` }));
      // arm: one reach per executed chunk
      const g = segAt(Math.min(s, NSTEP - 0.001));
      const tip = pose(s >= NSTEP ? 0 : (s - g.s0) / g.h);
      const wx = tip.x, wy = tip.y - HAND;
      const e = ik(wx, wy);
      set(link1, { transform: `translate(${SHOULDER.x} ${SHOULDER.y}) rotate(${deg(SHOULDER.x, SHOULDER.y, e.ex, e.ey).toFixed(2)})` });
      set(link2, { transform: `translate(${e.ex.toFixed(2)} ${e.ey.toFixed(2)}) rotate(${deg(e.ex, e.ey, wx, wy).toFixed(2)})` });
      set(elbow, { transform: `translate(${e.ex.toFixed(2)} ${e.ey.toFixed(2)})` });
      set(wrist, { transform: `translate(${wx.toFixed(2)} ${wy.toFixed(2)})` });
      set(hand, { transform: `translate(${wx.toFixed(2)} ${wy.toFixed(2)})` });
      const gap = 15 - 9 * tip.grip;
      set(f1, { x: -gap - 10 }); set(f2, { x: gap });
      // status strip
      stBelt.textContent = fast > 0.5 ? 'fast' : 'slow';
      stBelt.classList.toggle('hot', fast > 0.5);
      const highDelay = floorH(s) > 9;
      stDelay.textContent = highDelay ? 'high' : 'low';
      stDelay.classList.toggle('hot', highDelay);
      stH.textContent = String(g.h);
      const idx = SEGS.indexOf(g);
      if (idx !== lastSeg) { lastSeg = idx; ring.classList.remove('flash'); void (ring as unknown as SVGGraphicsElement).getBBox(); ring.classList.add('flash'); }
    };

    if (reduce) { draw(NSTEP, PERIOD); return; }
    const tick = (now: number) => {
      last = now;
      const t = ((now - t0) / 1000) % PERIOD;
      draw(Math.min(NSTEP, t / SWEEP * NSTEP), t);
      raf = visible && !document.hidden ? requestAnimationFrame(tick) : 0;
    };
    const resume = () => { if (!raf && visible && !document.hidden) { last = performance.now(); raf = requestAnimationFrame(tick); } };
    const io = new IntersectionObserver(([en]) => { visible = en.isIntersecting; resume(); });
    io.observe(el);
    document.addEventListener('visibilitychange', resume);
    draw(0, 0); raf = requestAnimationFrame(tick);
    return () => { cancelAnimationFrame(raf); io.disconnect(); document.removeEventListener('visibilitychange', resume); };
  }, []);

  return <div className="stage" ref={root}>
    <svg className="scene" viewBox={`0 0 ${SW} ${SH}`} role="img" aria-label="A robot arm beside a conveyor; the belt changes speed and the arm reaches down once per executed chunk.">
      <defs>
        <filter id="blur" x="-20%" y="-200%" width="140%" height="500%"><feGaussianBlur stdDeviation="5" /></filter>
        <linearGradient id="g-link" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#dde3e8" /><stop offset=".28" stopColor="#ffffff" /><stop offset=".62" stopColor="#f3f6f8" /><stop offset="1" stopColor="#c2cbd3" /></linearGradient>
        <linearGradient id="g-col" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stopColor="#d4dbe1" /><stop offset=".3" stopColor="#ffffff" /><stop offset=".7" stopColor="#f2f5f7" /><stop offset="1" stopColor="#c3ccd4" /></linearGradient>
        <radialGradient id="g-cap" cx=".38" cy=".34" r=".75"><stop offset="0" stopColor="#5b6670" /><stop offset=".55" stopColor="#323b44" /><stop offset="1" stopColor="#1c2228" /></radialGradient>
        <linearGradient id="g-belt" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#3d4852" /><stop offset="1" stopColor="#4b5761" /></linearGradient>
        <linearGradient id="g-rail" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#fbfcfd" /><stop offset=".5" stopColor="#e4e9ed" /><stop offset="1" stopColor="#cdd5dc" /></linearGradient>
        <linearGradient id="g-front" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#e9d3ad" /><stop offset="1" stopColor="#d6b98a" /></linearGradient>
        <linearGradient id="g-floor" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#e9eef2" /><stop offset="1" stopColor="#f4f6f8" /></linearGradient>
        <linearGradient id="g-fade" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stopColor="#fff" stopOpacity="0" /><stop offset=".09" stopColor="#fff" /><stop offset=".9" stopColor="#fff" /><stop offset="1" stopColor="#fff" stopOpacity="0" /></linearGradient>
        <mask id="m-belt"><rect x={BX0 - 2} y={120} width={BX1 - BX0 + DX + 4} height={BTOP - 116} fill="url(#g-fade)" /></mask>
      </defs>
      <rect className="floor-plane" x={0} y={FLOOR} width={SW} height={STRIP - FLOOR} />
      <line className="floor-line" x1={0} x2={SW} y1={FLOOR} y2={FLOOR} />
      <Conveyor />
      <g mask="url(#m-belt)">{BOXES.map((bx, i) => <g key={i} data-parcel transform={`translate(${BX0 + 30 + i * 70} 0)`}><Box {...bx} /></g>)}</g>
      <Robot />
      <g className="status">
        <rect className="status-bg" x={0} y={STRIP} width={SW} height={SH - STRIP} />
        <line className="status-rule" x1={0} x2={SW} y1={STRIP} y2={STRIP} />
        {[SW / 3, 2 * SW / 3].map(x => <line key={x} className="status-sep" x1={x} x2={x} y1={STRIP + 14} y2={SH - 14} />)}
        <text className="st-label" x={SW / 6} y={STRIP + 28}>BELT</text>
        <text className="st-value" x={SW / 6} y={STRIP + 61} data-st-belt>slow</text>
        <text className="st-label" x={SW / 2} y={STRIP + 28}>DELAY</text>
        <text className="st-value" x={SW / 2} y={STRIP + 61} data-st-delay>low</text>
        <text className="st-label" x={5 * SW / 6} y={STRIP + 28}>HORIZON</text>
        <text className="st-value st-h" x={5 * SW / 6} y={STRIP + 61}><tspan className="m">h</tspan> = <tspan data-st-h>20</tspan></text>
      </g>
    </svg>

    <svg className="chart" viewBox={`0 0 ${CW} ${CHH}`} role="img" aria-label="Horizon over deployment time. Fixed h = 32 becomes too sluggish when the belt speeds up; fixed h = 8 stalls when inference slows down; AnyH stays between the floor and the ceiling.">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#2c3e50" /></marker>
        <clipPath id="dial-clip"><rect data-clip x={TX0 - 6} y={0} width={X(NSTEP) - TX0 + 12} height={CHH} /></clipPath>
      </defs>
      <path className="band" d={`M ${TOP.join(' L ')} L ${[...BOT].reverse().join(' L ')} Z`} />
      {[8, 32].map(h => <line key={h} className="fixed" x1={TX0} x2={TX1} y1={Y(h)} y2={Y(h)} />)}
      <path className="ceil" d={`M ${TOP.join(' L ')}`} />
      <path className="floor" d={`M ${BOT.join(' L ')}`} />

      <text className="t-fixed" x={TX0 + 14} y={Y(32) + 28}>fixed <M v="h" /> = 32</text>
      <text className="t-fixed" x={TX0 + 14} y={Y(8) - 10}>fixed <M v="h" /> = 8</text>
      <text className="t-teal" x={X(76)} y={Y(ceilH(4)) - 18}><M v="h" sub="max" arg="(t)" />  reactivity ceiling</text>
      <text className="t-blue t-floorlbl" x={TX0} y={YB + 36}><M v="h" sub="min" arg="(t)" /> = 2<M v="L" />(<M v="t" />) + <M v="m" />  latency floor</text>
      <text className="t-cause t-teal" x={X(V32.centre)} y={Y(32) - 38}>belt speeds up</text>
      <text className="t-cause t-blue" x={X(V8.centre)} y={Y(8) - 24}>latency spike</text>

      <line className="axis" x1={TX0} y1={YB + 4} x2={TX0} y2={YT - 18} markerEnd="url(#arr)" />
      <line className="axis" x1={TX0} y1={YB + 4} x2={TX1 + 14} y2={YB + 4} markerEnd="url(#arr)" />
      {[8, 16, 32].map(h => <g key={h}><line className="axis" x1={TX0 - 6} x2={TX0} y1={Y(h)} y2={Y(h)} /><text className="tick" x={TX0 - 12} y={Y(h) + 8}>{h}</text></g>)}
      <text className="t-axis" x={20} y={YT - 28}>horizon <M v="h" /></text>
      <text className="t-axis t-time" x={TX1 + 14} y={YB + 36} textAnchor="end">deployment time</text>

      {[{ v: V32, h: 32, txt: 'too sluggish' }, { v: V8, h: 8, txt: 'stalls' }].map(({ v, h, txt }) => {
        const x = X(v.centre), y = Y(h);
        return <g key={h} className="fail on" data-fail={v.start}>
          <path d={`M${x - 9} ${y - 9} L${x + 9} ${y + 9} M${x - 9} ${y + 9} L${x + 9} ${y - 9}`} />
          <text x={x} y={y + 34}>{txt}</text>
        </g>;
      })}

      <g clipPath="url(#dial-clip)">
        <path className="dial" d={DIAL} />
        {SEGS.map(({ s0, h }) => <circle key={s0} className="dial-dot" cx={X(s0)} cy={Y(h)} r={5} />)}
      </g>
      <text className="t-dial" data-dial-label x={X(113)} y={Y(18) - 14}>AnyH <M v="h" arg="(t)" /></text>

      <text className="t-chunks" x={TX0} y={CY0 - 14}>executed chunks, one network pass each</text>
      {SEGS.map(({ s0, h }) => <g key={s0} className="chunk past" data-chunk>
        <rect x={X(s0) + 2} y={CY0} width={X(s0 + h) - X(s0) - 4} height={CHT} rx={8} />
        <text x={(X(s0) + X(s0 + h)) / 2} y={CY0 + CHT / 2 + 9}><tspan className="chunk-pre"><M v="h" /> = </tspan>{h}</text>
      </g>)}

      <g data-cursor className="cursor" transform={`translate(${X(NSTEP) - TX0} 0)`}>
        <line x1={TX0} x2={TX0} y1={YT - 10} y2={CY0 + CHT + 4} />
        <circle cx={TX0} cy={CY0 + CHT + 4} r={4} />
      </g>
    </svg>
  </div>;
}
