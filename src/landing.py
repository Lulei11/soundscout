"""Generate the Apple-style SoundScout landing page (self-contained).

Run:  python -m src.landing
"""
from __future__ import annotations

import base64
import json

import pandas as pd

from src.config import (
    CLEAN_TRACKS,
    CLEAN_USERS,
    FIGURES,
    ML_GENRES,
    REPORTS,
    ensure_dirs,
)

GREEN = "#1DB954"


def _b64(name: str) -> str:
    path = FIGURES / name
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _img(name: str, cls: str = "", lazy: bool = True) -> str:
    data = _b64(name)
    if not data:
        return ""
    loading = ' loading="lazy"' if lazy else ""
    return (f'<img class="{cls}" src="data:image/png;base64,{data}" '
            f'alt="{name}"{loading}>')


def _fmt(n: int) -> str:
    return f"{n:,}".replace(",", " ")


CSS = """
:root {
  --bg:#ffffff; --bg-alt:#f5f5f7; --dark:#000000; --text:#1d1d1f;
  --muted:#6e6e73; --line:rgba(0,0,0,.08); --green:#1db954;
  --green-dark:#0d7a3a; --blue:#0071e3; --card:#ffffff;
  --radius:28px; --nav:56px;
  --ease:cubic-bezier(.22,.61,.36,1);
}
* { box-sizing:border-box; }
html { scroll-behavior:smooth; -webkit-text-size-adjust:100%; }
body {
  margin:0; background:var(--bg); color:var(--text);
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text",
              "Helvetica Neue","Segoe UI",Arial,sans-serif;
  line-height:1.47; -webkit-font-smoothing:antialiased;
}
img { max-width:100%; display:block; }
a { color:inherit; text-decoration:none; }
button, input, select { font:inherit; }
::selection { background:rgba(29,185,84,.24); }
.wrap { max-width:1180px; margin:0 auto; padding:0 26px; }
.narrow { max-width:880px; margin:0 auto; }

/* ---------- progress + nav ---------- */
.progress {
  position:fixed; inset:0 auto auto 0; height:3px; width:0%;
  background:linear-gradient(90deg,#1db954,#7ef2a8); z-index:100;
  transition:width .1s linear;
}
.nav {
  position:sticky; top:0; z-index:90; height:var(--nav);
  background:rgba(255,255,255,.72); backdrop-filter:saturate(180%) blur(20px);
  -webkit-backdrop-filter:saturate(180%) blur(20px);
  border-bottom:1px solid transparent; transition:border-color .3s var(--ease),
  background .3s var(--ease);
}
.nav.scrolled { border-bottom-color:var(--line); background:rgba(255,255,255,.86); }
.nav .wrap { height:var(--nav); display:flex; align-items:center;
             justify-content:space-between; gap:20px; }
.logo { font-weight:700; font-size:19px; letter-spacing:-.03em; }
.logo i { font-style:normal; color:var(--green); }
.nav-links { display:flex; align-items:center; gap:26px; font-size:13px;
             color:#424245; }
.nav-links a { transition:color .2s; }
.nav-links a:hover { color:#000; }
.nav-cta { display:flex; align-items:center; gap:12px; }
.nav-toggle { display:none; background:none; border:0; padding:8px; cursor:pointer; }
.nav-toggle span { display:block; width:20px; height:1.6px; background:#1d1d1f;
                   margin:5px 0; transition:.25s var(--ease); }
.mobile-menu { display:none; position:fixed; top:var(--nav); left:0; right:0;
  background:rgba(255,255,255,.97); backdrop-filter:blur(20px);
  border-bottom:1px solid var(--line); padding:18px 26px 26px; z-index:89;
  transform:translateY(-8px); opacity:0; pointer-events:none;
  transition:.25s var(--ease); }
.mobile-menu.open { opacity:1; transform:none; pointer-events:auto; }
.mobile-menu a { display:block; padding:11px 0; font-size:17px; font-weight:600;
                 border-bottom:1px solid var(--line); }

/* ---------- buttons ---------- */
.btn {
  display:inline-flex; align-items:center; justify-content:center; gap:8px;
  background:var(--green); color:#06140a; border:0; border-radius:999px;
  padding:12px 22px; font-size:15px; font-weight:650; cursor:pointer;
  transition:transform .25s var(--ease), box-shadow .25s var(--ease),
             background .25s var(--ease);
  box-shadow:0 1px 2px rgba(0,0,0,.06);
}
.btn:hover { transform:translateY(-1px) scale(1.01);
             box-shadow:0 10px 30px rgba(29,185,84,.28); }
.btn:active { transform:scale(.99); }
.btn.blue { background:var(--blue); color:#fff; }
.btn.blue:hover { box-shadow:0 10px 30px rgba(0,113,227,.28); }
.btn.ghost { background:transparent; border:1px solid rgba(255,255,255,.28);
             color:#fff; box-shadow:none; }
.btn.ghost:hover { background:rgba(255,255,255,.08);
                   box-shadow:0 10px 30px rgba(0,0,0,.25); }
.btn.outline { background:transparent; border:1px solid rgba(0,0,0,.16);
               color:var(--text); box-shadow:none; }
.btn.outline:hover { background:rgba(0,0,0,.04); box-shadow:none; }
.btn.small { padding:9px 16px; font-size:13px; }
.link { color:var(--blue); font-size:15px; font-weight:500; }
.link:hover { text-decoration:underline; }

/* ---------- shared type ---------- */
.eyebrow { display:inline-block; font-size:12px; font-weight:700;
  letter-spacing:.08em; text-transform:uppercase; color:var(--green-dark); }
.eyebrow.light { color:#7ef2a8; }
h1,h2,h3 { margin:0; font-weight:700; letter-spacing:-.045em; line-height:1.04; }
h2 { font-size:clamp(36px,5vw,64px); }
h3 { font-size:clamp(24px,2.6vw,34px); }
.sub { color:var(--muted); font-size:clamp(17px,2vw,21px); line-height:1.45;
       letter-spacing:-.01em; max-width:720px; }
.section { padding:clamp(72px,10vw,132px) 0; }
.section.alt { background:var(--bg-alt); }
.section-head { margin-bottom:clamp(36px,5vw,64px); }
.section-head h2 { margin:14px 0 16px; }
.tiny { font-size:12px; color:var(--muted); }
.center { text-align:center; }
.center .sub { margin-left:auto; margin-right:auto; }

/* ---------- hero ---------- */
.hero { background:#000; color:#f5f5f7; overflow:hidden; position:relative;
        padding:clamp(64px,8vw,104px) 0 0; }
.hero::before, .hero::after {
  content:""; position:absolute; border-radius:50%; filter:blur(90px);
  opacity:.5; pointer-events:none;
}
.hero::before { width:520px; height:520px; left:-140px; top:-120px;
  background:radial-gradient(circle,rgba(29,185,84,.55),transparent 65%); }
.hero::after { width:620px; height:620px; right:-180px; top:40px;
  background:radial-gradient(circle,rgba(0,113,227,.35),transparent 65%); }
.hero .wrap { position:relative; z-index:1; }
.hero-grid { display:grid; grid-template-columns:1.02fr .98fr; gap:56px;
             align-items:center; min-height:min(680px,78vh); }
.hero h1 { font-size:clamp(46px,6.6vw,92px); letter-spacing:-.055em;
           margin:20px 0 24px; }
.hero h1 em { font-style:normal; color:var(--green); }
.hero .lead { color:#a1a1a6; font-size:clamp(17px,1.9vw,21px); max-width:560px;
              margin:0 0 30px; }
.hero .cta { display:flex; gap:14px; flex-wrap:wrap; align-items:center; }
.hero .fine { margin-top:18px; color:#86868b; font-size:13px; }
.hero-visual { perspective:1200px; position:relative; }
.window {
  background:#0b0b0c; border:1px solid rgba(255,255,255,.12);
  border-radius:18px; overflow:hidden;
  box-shadow:0 50px 120px rgba(0,0,0,.65), 0 0 0 1px rgba(255,255,255,.04) inset;
  transform:rotateX(2deg) rotateY(-4deg) translateZ(0);
  transition:transform .4s var(--ease);
  will-change:transform;
}
.window-bar { display:flex; align-items:center; gap:6px; padding:11px 14px;
  border-bottom:1px solid rgba(255,255,255,.08); background:#141416; }
.window-bar i { width:9px; height:9px; border-radius:50%; background:#3a3a3d; }
.window-bar i:nth-child(1){background:#ff5f57;} .window-bar i:nth-child(2){background:#febc2e;}
.window-bar i:nth-child(3){background:#28c840;}
.window-bar span { margin-left:10px; font-size:11px; color:#86868b; }
.window img { width:100%; }
.float {
  position:absolute; background:rgba(28,28,30,.84); border:1px solid rgba(255,255,255,.14);
  border-radius:16px; padding:12px 14px; backdrop-filter:blur(20px);
  box-shadow:0 18px 40px rgba(0,0,0,.45); font-size:12px; color:#a1a1a6;
  display:flex; flex-direction:column; gap:2px; min-width:122px;
  will-change:transform;
}
.float b { color:#fff; font-size:19px; letter-spacing:-.03em; }
.float.green b { color:#7ef2a8; }
.float.f1 { top:7%; left:-7%; }
.float.f2 { top:44%; right:-8%; }
.float.f3 { bottom:4%; left:8%; }
.hero-strip { display:grid; grid-template-columns:repeat(4,1fr); gap:1px;
  border-top:1px solid rgba(255,255,255,.12); margin-top:clamp(40px,6vw,72px); }
.hero-stat { padding:26px 4px 30px; }
.hero-stat b { display:block; font-size:clamp(26px,3.2vw,40px);
  letter-spacing:-.04em; color:#f5f5f7; }
.hero-stat span { color:#86868b; font-size:13px; }
.hero-stat + .hero-stat { padding-left:26px;
  border-left:1px solid rgba(255,255,255,.12); }

/* ---------- problem ---------- */
.problem-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }
.problem {
  background:var(--card); border-radius:var(--radius); padding:32px;
  border:1px solid var(--line); transition:transform .35s var(--ease),
  box-shadow .35s var(--ease);
}
.problem:hover { transform:translateY(-4px); box-shadow:0 24px 50px rgba(0,0,0,.07); }
.problem .num { font-size:13px; font-weight:700; color:var(--green-dark);
  letter-spacing:.06em; }
.problem h3 { font-size:24px; margin:18px 0 10px; letter-spacing:-.03em; }
.problem p { margin:0; color:var(--muted); font-size:15.5px; }

/* ---------- sticky story ---------- */
.story { background:var(--bg-alt); }
.story-grid { display:grid; grid-template-columns:.82fr 1.18fr; gap:64px;
  align-items:start; }
.story-sticky { position:sticky; top:calc(var(--nav) + 48px); }
.story-sticky h2 { margin:14px 0 18px; }
.story-sticky .sub { font-size:17px; margin-bottom:34px; }
.story-nav { display:flex; flex-direction:column; gap:6px; }
.story-step { display:flex; align-items:center; gap:14px; background:none;
  border:0; text-align:left; padding:14px 16px; border-radius:14px;
  color:var(--muted); cursor:pointer; font-size:15px; font-weight:600;
  transition:.25s var(--ease); }
.story-step span { font-size:11px; font-weight:700; letter-spacing:.08em;
  color:#a1a1a6; min-width:22px; }
.story-step:hover { background:rgba(0,0,0,.04); color:var(--text); }
.story-step.active { background:#fff; color:var(--text);
  box-shadow:0 8px 24px rgba(0,0,0,.06); }
.story-step.active span { color:var(--green-dark); }
.story-progress { height:2px; background:rgba(0,0,0,.08); margin:20px 16px 0;
  border-radius:2px; overflow:hidden; }
.story-progress i { display:block; height:100%; width:0%; background:var(--green);
  transition:width .45s var(--ease); }
.story-panels { display:flex; flex-direction:column; gap:34px; }
.story-panel { background:#fff; border:1px solid var(--line);
  border-radius:32px; padding:22px; min-height:62vh;
  display:grid; grid-template-columns:1.1fr .9fr; gap:26px; align-items:center;
  opacity:.55; transform:scale(.985); transition:opacity .45s var(--ease),
  transform .45s var(--ease), box-shadow .45s var(--ease); }
.story-panel.active { opacity:1; transform:none;
  box-shadow:0 30px 70px rgba(0,0,0,.08); }
.story-media { background:var(--bg-alt); border-radius:20px; padding:14px;
  overflow:hidden; }
.story-media img { border-radius:12px; }
.story-copy { padding:12px 12px 12px 0; }
.story-kicker { font-size:11px; font-weight:700; letter-spacing:.1em;
  text-transform:uppercase; color:var(--green-dark); }
.story-copy h3 { margin:12px 0 12px; }
.story-copy p { color:var(--muted); font-size:15px; margin:0 0 16px; }
.ticks { list-style:none; padding:0; margin:0; }
.ticks li { position:relative; padding:6px 0 6px 24px; font-size:14px;
  color:#333; }
.ticks li::before { content:"✓"; position:absolute; left:0; top:6px;
  color:var(--green-dark); font-weight:800; }

/* ---------- bento ---------- */
.bento { display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }
.bento .b-card { background:var(--bg-alt); border-radius:var(--radius);
  padding:30px; min-height:210px; display:flex; flex-direction:column;
  justify-content:space-between; transition:transform .35s var(--ease),
  box-shadow .35s var(--ease); }
.bento .b-card:hover { transform:translateY(-4px);
  box-shadow:0 24px 50px rgba(0,0,0,.07); }
.bento .b-card.dark { background:#000; color:#f5f5f7; }
.bento .b-card.dark p { color:#a1a1a6; }
.bento .b-card.green { background:#e9f9ef; }
.bento .b-card.wide { grid-column:span 2; }
.bento h3 { font-size:23px; letter-spacing:-.03em; margin-bottom:8px; }
.bento p { margin:0; color:var(--muted); font-size:14.5px; }
.bento .big { font-size:clamp(30px,4vw,50px); font-weight:700;
  letter-spacing:-.05em; line-height:1; }
.bento .b-icon { width:38px; height:38px; border-radius:12px; display:grid;
  place-items:center; background:rgba(29,185,84,.14); font-size:18px;
  margin-bottom:18px; }

/* ---------- A&R demo ---------- */
.demo { background:#000; color:#f5f5f7; position:relative; overflow:hidden; }
.demo::before { content:""; position:absolute; width:640px; height:640px;
  right:-220px; top:-180px; border-radius:50%; filter:blur(100px);
  background:radial-gradient(circle,rgba(29,185,84,.35),transparent 65%); }
.demo .wrap { position:relative; z-index:1; }
.demo-grid { display:grid; grid-template-columns:.9fr 1.1fr; gap:56px;
  align-items:center; }
.demo .sub { color:#a1a1a6; }
.demo-card { background:#111113; border:1px solid rgba(255,255,255,.12);
  border-radius:32px; padding:28px; box-shadow:0 40px 100px rgba(0,0,0,.5); }
.demo-badge { display:inline-flex; align-items:center; gap:7px; font-size:11px;
  font-weight:700; letter-spacing:.06em; text-transform:uppercase;
  color:#7ef2a8; background:rgba(29,185,84,.12); padding:6px 10px;
  border-radius:999px; margin-bottom:18px; }
.demo-badge i { width:6px; height:6px; border-radius:50%; background:#1db954;
  box-shadow:0 0 10px #1db954; }
.control { margin-bottom:16px; }
.control label { display:flex; justify-content:space-between; font-size:12.5px;
  color:#a1a1a6; margin-bottom:8px; }
.control output { color:#fff; font-variant-numeric:tabular-nums; }
input[type=range] { -webkit-appearance:none; appearance:none; width:100%;
  height:4px; border-radius:4px; background:rgba(255,255,255,.16); outline:none; }
input[type=range]::-webkit-slider-thumb { -webkit-appearance:none; width:20px;
  height:20px; border-radius:50%; background:#fff; cursor:pointer;
  box-shadow:0 2px 8px rgba(0,0,0,.4); }
input[type=range]::-moz-range-thumb { width:20px; height:20px; border:0;
  border-radius:50%; background:#fff; cursor:pointer; }
.demo-row { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
select { width:100%; background:#1c1c1e; color:#fff; border:1px solid
  rgba(255,255,255,.16); border-radius:12px; padding:11px 12px; cursor:pointer; }
.result { display:grid; grid-template-columns:auto 1fr; gap:22px; align-items:center;
  margin-top:24px; padding-top:24px; border-top:1px solid rgba(255,255,255,.12); }
.gauge { --p:50; width:132px; aspect-ratio:1; border-radius:50%;
  background:conic-gradient(#1db954 calc(var(--p) * 1%), rgba(255,255,255,.1) 0);
  display:grid; place-items:center; position:relative;
  transition:background .4s var(--ease); }
.gauge::before { content:""; position:absolute; inset:9px; border-radius:50%;
  background:#111113; }
.gauge div { position:relative; text-align:center; }
.gauge b { display:block; font-size:34px; letter-spacing:-.04em; line-height:1; }
.gauge span { font-size:10px; color:#86868b; text-transform:uppercase;
  letter-spacing:.08em; }
.result-metrics { display:grid; grid-template-columns:1fr 1fr; gap:10px 16px; }
.result-metrics span { display:block; font-size:11px; color:#86868b;
  text-transform:uppercase; letter-spacing:.06em; }
.result-metrics b { font-size:19px; letter-spacing:-.02em; }
.demo-verdict { grid-column:1/-1; color:#d2d2d7; font-size:13.5px;
  line-height:1.5; }
.demo-advice { color:#86868b; font-size:12.5px; margin-top:4px; }
.demo-advice b { color:#f5f5f7; }

/* ---------- personas ---------- */
.persona-head { display:flex; align-items:flex-end; justify-content:space-between;
  gap:24px; margin-bottom:34px; }
.car-btns { display:flex; gap:8px; }
.car-btn { width:38px; height:38px; border-radius:50%; border:1px solid var(--line);
  background:#fff; cursor:pointer; font-size:16px; display:grid; place-items:center;
  transition:.2s var(--ease); }
.car-btn:hover { background:#000; color:#fff; }
.persona-track { display:flex; gap:18px; overflow-x:auto; scroll-snap-type:x mandatory;
  padding:6px 4px 24px; scrollbar-width:none; }
.persona-track::-webkit-scrollbar { display:none; }
.persona-card { flex:0 0 300px; scroll-snap-align:start; background:#fff;
  border-radius:26px; padding:26px; border:1px solid var(--line);
  transition:transform .3s var(--ease), box-shadow .3s var(--ease); }
.persona-card:hover { transform:translateY(-4px);
  box-shadow:0 20px 44px rgba(0,0,0,.08); }
.persona-card .rank { font-size:11px; font-weight:700; color:#a1a1a6;
  letter-spacing:.08em; }
.persona-card h3 { font-size:21px; margin:12px 0 4px; letter-spacing:-.03em; }
.persona-card .genre { color:var(--green-dark); font-size:13px;
  font-weight:650; margin-bottom:18px; }
.persona-size { font-size:34px; font-weight:700; letter-spacing:-.04em; }
.persona-meta { display:flex; justify-content:space-between; margin-top:16px;
  padding-top:16px; border-top:1px solid var(--line); font-size:12px;
  color:var(--muted); }
.persona-meta b { display:block; color:var(--text); font-size:15px; }
.testimonial { margin-top:44px; display:grid; grid-template-columns:1fr 1fr;
  gap:18px; }
.quote { background:#fff; border-radius:24px; padding:26px; border:1px solid
  var(--line); font-size:15px; color:#333; }
.quote b { display:block; margin-top:12px; font-size:12px; color:var(--muted); }

/* ---------- pricing ---------- */
.pricing-head { display:flex; align-items:flex-end; justify-content:space-between;
  gap:24px; margin-bottom:40px; flex-wrap:wrap; }
.billing { display:inline-flex; background:#e8e8ed; border-radius:999px;
  padding:4px; gap:2px; }
.billing button { border:0; background:none; border-radius:999px; padding:8px 16px;
  font-size:13px; font-weight:600; color:#424245; cursor:pointer;
  transition:.25s var(--ease); }
.billing button.active { background:#fff; color:#000;
  box-shadow:0 2px 8px rgba(0,0,0,.08); }
.pricing { display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }
.price { background:#fff; border:1px solid var(--line); border-radius:28px;
  padding:30px; display:flex; flex-direction:column;
  transition:transform .3s var(--ease), box-shadow .3s var(--ease); }
.price:hover { transform:translateY(-3px); box-shadow:0 24px 50px rgba(0,0,0,.07); }
.price.hot { border:2px solid var(--green);
  box-shadow:0 24px 60px rgba(29,185,84,.15); }
.price h3 { font-size:19px; margin-bottom:4px; }
.price .for { color:var(--muted); font-size:13px; min-height:38px; }
.amount { font-size:40px; font-weight:700; letter-spacing:-.05em;
  margin:14px 0 2px; line-height:1; }
.amount small { font-size:14px; font-weight:500; color:var(--muted);
  letter-spacing:0; }
.price-note { font-size:12px; color:var(--muted); min-height:18px; }
.price ul { list-style:none; padding:0; margin:22px 0 26px; }
.price li { position:relative; padding:7px 0 7px 24px; font-size:14px; }
.price li::before { content:"✓"; position:absolute; left:0; color:var(--green-dark);
  font-weight:800; }
.price .btn { margin-top:auto; }
.badge { font-size:11px; font-weight:700; color:var(--green-dark);
  background:#e9f9ef; padding:4px 9px; border-radius:999px; }

/* ---------- faq ---------- */
.faq { max-width:820px; margin:0 auto; }
.faq-item { border-bottom:1px solid var(--line); }
.faq-q { width:100%; display:flex; align-items:center; justify-content:space-between;
  gap:20px; background:none; border:0; text-align:left; padding:22px 2px;
  font-size:17px; font-weight:600; cursor:pointer; color:var(--text); }
.faq-q i { font-style:normal; font-size:20px; color:#a1a1a6;
  transition:transform .3s var(--ease); }
.faq-item.open .faq-q i { transform:rotate(45deg); }
.faq-a { max-height:0; overflow:hidden; transition:max-height .4s var(--ease); }
.faq-a p { margin:0 0 22px; color:var(--muted); font-size:15px; max-width:720px; }

/* ---------- cta + footer ---------- */
.cta-box { background:#000; color:#f5f5f7; border-radius:36px; padding:
  clamp(40px,6vw,78px); text-align:center; position:relative; overflow:hidden; }
.cta-box::before { content:""; position:absolute; width:560px; height:560px;
  left:50%; bottom:-420px; transform:translateX(-50%); border-radius:50%;
  background:radial-gradient(circle,rgba(29,185,84,.4),transparent 65%);
  filter:blur(70px); }
.cta-box h2 { margin:0 0 16px; position:relative; }
.cta-box p { color:#a1a1a6; font-size:18px; margin:0 auto 28px; max-width:600px;
  position:relative; }
.cta-box .cta { justify-content:center; position:relative; }
footer { padding:44px 0 64px; color:#86868b; font-size:12.5px; }
.footer-grid { display:grid; grid-template-columns:1.4fr 1fr 1fr 1fr; gap:30px;
  padding-bottom:34px; border-bottom:1px solid var(--line); }
footer h4 { color:#1d1d1f; font-size:12px; margin:0 0 12px; }
footer a { display:block; padding:4px 0; }
footer a:hover { color:#1d1d1f; }
.footer-note { padding-top:24px; max-width:820px; }
.to-top { position:fixed; right:24px; bottom:24px; width:44px; height:44px;
  border-radius:50%; border:1px solid var(--line); background:rgba(255,255,255,.86);
  backdrop-filter:blur(20px); cursor:pointer; display:grid; place-items:center;
  opacity:0; pointer-events:none; transform:translateY(8px); z-index:80;
  transition:.3s var(--ease); }
.to-top.show { opacity:1; pointer-events:auto; transform:none; }
.to-top:hover { background:#000; color:#fff; }

/* ---------- reveal ---------- */
.reveal { opacity:0; transform:translateY(26px);
  transition:opacity .8s var(--ease), transform .8s var(--ease);
  transition-delay:var(--d,0s); }
.reveal.in { opacity:1; transform:none; }

@media (max-width:980px) {
  .hero-grid, .story-grid, .demo-grid { grid-template-columns:1fr; }
  .hero-grid { min-height:0; gap:48px; }
  .hero-visual { max-width:640px; }
  .float.f1 { left:0; } .float.f2 { right:0; }
  .problem-grid, .bento, .pricing { grid-template-columns:1fr 1fr; }
  .bento .b-card.wide { grid-column:span 2; }
  .story-sticky { position:static; }
  .story-panels { gap:22px; }
  .story-panel { min-height:0; grid-template-columns:1fr; }
  .footer-grid { grid-template-columns:1fr 1fr; }
}
@media (max-width:720px) {
  .nav-links { display:none; }
  .nav-toggle { display:block; }
  .hero-strip { grid-template-columns:1fr 1fr; }
  .hero-stat:nth-child(3) { border-left:0; padding-left:0; }
  .hero-stat:nth-child(n+3) { border-top:1px solid rgba(255,255,255,.12); }
  .problem-grid, .bento, .pricing, .testimonial { grid-template-columns:1fr; }
  .bento .b-card.wide { grid-column:span 1; }
  .persona-head, .pricing-head { flex-direction:column; align-items:flex-start; }
  .demo-card { padding:20px; }
  .result { grid-template-columns:1fr; }
  .gauge { margin:0 auto; }
  .footer-grid { grid-template-columns:1fr 1fr; }
  .float { display:none; }
}
@media (prefers-reduced-motion:reduce) {
  html { scroll-behavior:auto; }
  .reveal { opacity:1; transform:none; transition:none; }
  .window { transition:none; transform:none; }
  * { animation-duration:.001ms !important; transition-duration:.001ms !important; }
}
"""

JS = r"""
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // scroll progress + nav + to-top
  const bar = $('#progress'), nav = $('#nav'), toTop = $('#toTop');
  const onScroll = () => {
    const h = document.documentElement;
    const max = h.scrollHeight - h.clientHeight;
    bar.style.width = (max > 0 ? (h.scrollTop / max) * 100 : 0) + '%';
    nav.classList.toggle('scrolled', h.scrollTop > 8);
    toTop.classList.toggle('show', h.scrollTop > 900);
  };
  addEventListener('scroll', onScroll, { passive: true });
  onScroll();
  toTop.addEventListener('click', () => scrollTo({ top: 0, behavior: 'smooth' }));

  // mobile menu
  const toggle = $('#navToggle'), menu = $('#mobileMenu');
  toggle.addEventListener('click', () => {
    const open = menu.classList.toggle('open');
    toggle.setAttribute('aria-expanded', open);
  });
  $$('#mobileMenu a').forEach(a => a.addEventListener('click', () => {
    menu.classList.remove('open'); toggle.setAttribute('aria-expanded', 'false');
  }));

  // reveal on scroll
  if (!reduce) {
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
    }, { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
    $$('.reveal').forEach(el => io.observe(el));
  } else {
    $$('.reveal').forEach(el => el.classList.add('in'));
  }

  // animated counters
  const fmt = n => n.toLocaleString('ru-RU');
  const cio = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (!e.isIntersecting) return;
      const el = e.target, target = +el.dataset.count, suffix = el.dataset.suffix || '';
      const dur = 1400, t0 = performance.now();
      const tick = t => {
        const p = Math.min(1, (t - t0) / dur);
        const eased = 1 - Math.pow(1 - p, 3);
        el.textContent = fmt(Math.round(target * eased)) + suffix;
        if (p < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick); cio.unobserve(el);
    });
  }, { threshold: 0.5 });
  $$('[data-count]').forEach(el => cio.observe(el));

  // sticky story
  const panels = $$('.story-panel'), steps = $$('.story-step'), sp = $('#storyProgress');
  const setStep = i => {
    steps.forEach((s, j) => s.classList.toggle('active', i === j));
    panels.forEach((p, j) => p.classList.toggle('active', i === j));
    if (sp) sp.style.width = ((i + 1) / panels.length * 100) + '%';
  };
  steps.forEach((b, i) => b.addEventListener('click', () => {
    panels[i].scrollIntoView({ behavior: 'smooth', block: 'center' });
  }));
  const sio = new IntersectionObserver(entries => {
    entries.forEach(e => { if (e.isIntersecting) setStep(panels.indexOf(e.target)); });
  }, { rootMargin: '-38% 0px -46% 0px', threshold: 0 });
  panels.forEach(p => sio.observe(p));
  setStep(0);

  // hero parallax
  const win = $('#heroWindow');
  if (!reduce && matchMedia('(pointer:fine)').matches && win) {
    const floats = $$('.float');
    addEventListener('mousemove', e => {
      const x = e.clientX / innerWidth - 0.5, y = e.clientY / innerHeight - 0.5;
      win.style.transform = `rotateX(${-y * 3}deg) rotateY(${x * 5}deg) translateZ(0)`;
      floats.forEach((f, i) => {
        const d = (i + 1) * 5;
        f.style.transform = `translate3d(${x * d}px, ${y * d}px, 0)`;
      });
    }, { passive: true });
  }

  // persona carousel
  const track = $('#personaTrack');
  $$('.car-btn').forEach(b => b.addEventListener('click', () => {
    track.scrollBy({ left: (+b.dataset.dir) * 330, behavior: 'smooth' });
  }));

  // pricing toggle
  const yearly = $('#billingYearly'), monthly = $('#billingMonthly');
  const prices = $$('.price-amount');
  const setBilling = y => {
    yearly.classList.toggle('active', y); monthly.classList.toggle('active', !y);
    prices.forEach(el => {
      const m = +el.dataset.month, yr = +el.dataset.year;
      el.innerHTML = '₽ ' + fmt(y ? yr : m) + '<small> / мес</small>';
    });
    $$('.price-note').forEach(n => { n.textContent = y ? 'при оплате за год · −20%' : 'при оплате помесячно'; });
  };
  yearly.addEventListener('click', () => setBilling(true));
  monthly.addEventListener('click', () => setBilling(false));
  setBilling(false);

  // FAQ accordion
  $$('.faq-item').forEach(item => {
    const q = $('.faq-q', item), a = $('.faq-a', item);
    q.addEventListener('click', () => {
      const open = item.classList.toggle('open');
      q.setAttribute('aria-expanded', open);
      a.style.maxHeight = open ? a.scrollHeight + 'px' : '0px';
    });
  });
  addEventListener('resize', () => {
    $$('.faq-item.open .faq-a').forEach(a => { a.style.maxHeight = a.scrollHeight + 'px'; });
  });

  // ---------------- A&R live demo ----------------
  const TARGET = {
    pop:   { pop: 46, energy: .72, dance: .66, val: .60, ac: .12, tempo: 118 },
    rap:   { pop: 42, energy: .70, dance: .68, val: .50, ac: .10, tempo: 92 },
    rock:  { pop: 40, energy: .86, dance: .48, val: .45, ac: .06, tempo: 138 },
    latin: { pop: 42, energy: .75, dance: .72, val: .70, ac: .12, tempo: 105 },
    'r&b': { pop: 36, energy: .60, dance: .65, val: .52, ac: .18, tempo: 100 },
    edm:   { pop: 31, energy: .82, dance: .70, val: .50, ac: .05, tempo: 128 }
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const fields = ['energy', 'dance', 'val', 'ac', 'tempo'];
  const inputs = {
    energy: $('#arEnergy'), dance: $('#arDance'), val: $('#arValence'),
    ac: $('#arAcoustic'), tempo: $('#arTempo')
  };
  const outs = {
    energy: $('#outEnergy'), dance: $('#outDance'), val: $('#outValence'),
    ac: $('#outAcoustic'), tempo: $('#outTempo')
  };
  const genreEl = $('#arGenre');
  const scoreEl = $('#arScore'), gauge = $('#arGauge');
  const popEl = $('#arPop'), hitEl = $('#arHit'), verdictEl = $('#arVerdict');
  const adviceEl = $('#arAdvice'), modeEl = $('#arMode');
  let timer = null, seq = 0;

  const read = () => {
    const v = {};
    fields.forEach(f => { v[f] = f === 'tempo' ? +inputs[f].value : +inputs[f].value; });
    v.genre = genreEl.value;
    return v;
  };
  const local = v => {
    const t = TARGET[v.genre] || TARGET.pop;
    const diff = [
      Math.abs(v.energy - t.energy) / .35,
      Math.abs(v.dance - t.dance) / .35,
      Math.abs(v.val - t.val) / .35,
      Math.abs(v.ac - t.ac) / .30,
      Math.abs(v.tempo - t.tempo) / 45
    ].map(x => Math.min(1, x));
    const fit = 1 - diff.reduce((a, b) => a + b, 0) / diff.length;
    const pop = clamp(t.pop + 14 * (fit - .5) + 6 * (v.energy - .5), 5, 95);
    const hit = clamp(.04 + .52 * fit + .08 * (v.energy - .5), .01, .92);
    const ar = 100 * (.55 * hit + .45 * fit);
    const pairs = [
      ['энергии', v.energy, t.energy, .1],
      ['танцевальности', v.dance, t.dance, .1],
      ['настроения', v.val, t.val, .1],
      ['акустичности', v.ac, t.ac, .08],
      ['темпа', v.tempo, t.tempo, 10]
    ].filter(x => Math.abs(x[1] - x[2]) > x[3])
     .sort((a, b) => Math.abs(b[1] - b[2]) - Math.abs(a[1] - a[2]))
     .slice(0, 2)
     .map(x => {
       const dir = x[2] > x[1] ? 'увеличить' : 'снизить';
       const unit = x[0] === 'темпа' ? ' BPM' : '';
       return `${dir} <b>${x[0]}</b>: ${x[1].toFixed(2)}${unit} → ${x[2].toFixed(2)}${unit}`;
     });
    const verdict = ar >= 70 ? 'Сильный кандидат: звучание близко к хитам жанра.'
      : ar >= 55 ? 'Средний потенциал: есть точки роста.'
      : 'Слабый потенциал: профиль заметно отличается от хитов.';
    return {
      ar_score: ar, popularity: pop, hit_probability: hit, verdict,
      advice: pairs.length ? pairs : ['Профиль уже близок к хиту — сильных правок нет.']
    };
  };
  const render = (r, live) => {
    const score = Math.round(r.ar_score);
    scoreEl.textContent = score;
    gauge.style.setProperty('--p', score);
    popEl.textContent = Math.round(r.popularity);
    hitEl.textContent = Math.round(r.hit_probability * 100) + '%';
    verdictEl.textContent = r.verdict || '';
    const adv = (r.advice || []).slice(0, 2).map(x => '<div>• ' +
      String(x).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>') + '</div>').join('');
    adviceEl.innerHTML = adv;
    modeEl.innerHTML = '<i></i>' + (live ? 'Live API · модель' : 'Демо-режим · эвристика');
    modeEl.title = live ? 'Ответ настоящей модели /ar-score' : 'API недоступен — показана локальная оценка';
  };
  const update = () => {
    const v = read();
    fields.forEach(f => {
      outs[f].textContent = f === 'tempo' ? Math.round(v[f]) + ' BPM' : (+v[f]).toFixed(2);
    });
    render(local(v), false);
    clearTimeout(timer);
    const my = ++seq;
    timer = setTimeout(async () => {
      try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 1200);
        const res = await fetch('http://localhost:8000/ar-score', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            playlist_genre: v.genre, danceability: v.dance, energy: v.energy,
            valence: v.val, acousticness: v.ac, tempo: v.tempo,
            loudness: -6, speechiness: .07, instrumentalness: .02,
            liveness: .18, duration_min: 3.6, key: 5, mode: 1, release_year: 2019
          }), signal: ctrl.signal
        });
        clearTimeout(t);
        if (!res.ok) throw new Error('bad');
        const data = await res.json();
        if (my === seq) render(data, true);
      } catch (e) { /* keep local score */ }
    }, 380);
  };
  fields.forEach(f => inputs[f].addEventListener('input', update));
  genreEl.addEventListener('change', update);
  update();
})();
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SoundScout — аудиторная аналитика для музыки</title>
<meta name="description" content="Персоны аудитории, медиаплан, A&R-скоринг и динамика по годам на данных Spotify-типа.">
<style>__CSS__</style></head>
<body>
<div class="progress" id="progress"></div>

<nav class="nav" id="nav"><div class="wrap">
  <a class="logo" href="#top">Sound<i>Scout</i></a>
  <div class="nav-links">
    <a href="#problem">Проблема</a>
    <a href="#product">Продукт</a>
    <a href="#demo">A&amp;R демо</a>
    <a href="#hypotheses">Гипотезы</a>
    <a href="#personas">Персоны</a>
    <a href="#pricing">Тарифы</a>
    <a href="#faq">FAQ</a>
  </div>
  <div class="nav-cta">
    <a class="btn small" href="http://localhost:8501" target="_blank">Открыть дашборд</a>
    <button class="nav-toggle" id="navToggle" aria-label="Меню" aria-expanded="false">
      <span></span><span></span>
    </button>
  </div>
</div></nav>
<div class="mobile-menu" id="mobileMenu">
  <a href="#problem">Проблема</a><a href="#product">Продукт</a>
  <a href="#demo">A&amp;R демо</a><a href="#hypotheses">Гипотезы</a><a href="#personas">Персоны</a>
  <a href="#pricing">Тарифы</a><a href="#faq">FAQ</a>
</div>

<header class="hero" id="top"><div class="wrap">
  <div class="hero-grid">
    <div>
      <span class="eyebrow light">Spotify intelligence · MVP</span>
      <h1>Кто слушает.<br>Что слушает.<br><em>Кому продавать.</em></h1>
      <p class="lead">SoundScout превращает данные о слушателях и треках в
        персоны, медиаплан и A&amp;R-скоринг. Один инструмент вместо трёх
        подрядчиков и Excel.</p>
      <div class="cta">
        <a class="btn" href="#demo">Попробовать A&amp;R</a>
        <a class="btn ghost" href="#product">Смотреть продукт</a>
      </div>
      <div class="fine">Демо на открытых данных · без установки · API и дашборд в комплекте</div>
    </div>
    <div class="hero-visual">
      <div class="float f1"><span>Топ-жанр</span><b>__TOP_GENRE__</b><span>__TOP_GENRE_SHARE__% аудитории</span></div>
      <div class="float f2 green"><span>Рекламный инвентарь</span><b>__FREE_SHARE__%</b><span>на Free-тарифе</span></div>
      <div class="float f3"><span>Хит-модель</span><b>ROC-AUC __AUC__</b><span>честные метрики</span></div>
      <div class="window" id="heroWindow">
        <div class="window-bar"><i></i><i></i><i></i><span>soundscout · обзор</span></div>
        __HERO_IMG__
      </div>
    </div>
  </div>
  <div class="hero-strip">
    <div class="hero-stat"><b data-count="__N_USERS__">0</b><span>респондентов в опросе</span></div>
    <div class="hero-stat"><b data-count="__N_TRACKS__">0</b><span>треков в каталоге</span></div>
    <div class="hero-stat"><b data-count="5">0</b><span>персон аудитории</span></div>
    <div class="hero-stat"><b data-count="8">0</b><span>эндпоинтов API</span></div>
  </div>
</div></header>

<section class="section" id="problem"><div class="wrap">
  <div class="section-head reveal">
    <span class="eyebrow">Проблема</span>
    <h2>Данные есть.<br>Решений — нет.</h2>
    <p class="sub">Музыкальные команды тонут в выгрузках: Spotify for Artists,
      чарты, соцсети, опросы. Но никто не отвечает на три простых вопроса.</p>
  </div>
  <div class="problem-grid">
    <div class="problem reveal" style="--d:.05s">
      <div class="num">01</div><h3>Кто наша аудитория?</h3>
      <p>Возраст и пол почти не объясняют вкус. Нужны поведенческие сегменты:
         как слушают, где, когда и за что готовы платить.</p>
    </div>
    <div class="problem reveal" style="--d:.12s">
      <div class="num">02</div><h3>Куда уходит реклама?</h3>
      <p>Бюджет льют «на молодёжь 18–24». А рекламный инвентарь — это Free-тариф
         с конкретными жанрами, устройствами и временем суток.</p>
    </div>
    <div class="problem reveal" style="--d:.19s">
      <div class="num">03</div><h3>Станет ли трек хитом?</h3>
      <p>Релиз решается на слух и интуиции. Нет быстрого ответа: чего не хватает
         звучанию до профиля хитов жанра.</p>
    </div>
  </div>
</div></section>

<section class="section story" id="product"><div class="wrap">
  <div class="story-grid">
    <div class="story-sticky reveal">
      <span class="eyebrow">Продукт</span>
      <h2>Один пайплайн.<br>Четыре решения.</h2>
      <p class="sub">Не «ещё один дашборд». Каждый экран заканчивается
        рекомендацией: кому показать, что поправить, когда релизить.</p>
      <div class="story-nav">
        <button class="story-step active" data-step="0"><span>01</span>Персоны и сегменты</button>
        <button class="story-step" data-step="1"><span>02</span>Free vs Premium</button>
        <button class="story-step" data-step="2"><span>03</span>Рекламный медиаплан</button>
        <button class="story-step" data-step="3"><span>04</span>Динамика по годам</button>
      </div>
      <div class="story-progress"><i id="storyProgress"></i></div>
    </div>
    <div class="story-panels">__STORY_PANELS__</div>
  </div>
</div></section>

<section class="section"><div class="wrap">
  <div class="section-head center reveal">
    <span class="eyebrow">Возможности</span>
    <h2>Всё, что нужно команде.</h2>
    <p class="sub">Шесть модулей, один набор метрик. Дашборд, API, отчёт и
      лендинг считаются из одних данных — цифры не расходятся.</p>
  </div>
  <div class="bento">
    <div class="b-card dark wide reveal">
      <div><div class="b-icon">🎚</div><h3>A&amp;R X-ray</h3>
      <p>Скоринг трека: ожидаемая популярность, вероятность хита и конкретные
         правки по звучанию относительно хитов жанра.</p></div>
      <div class="big" style="margin-top:26px">AR-score<br><span style="color:#7ef2a8">0–100</span></div>
    </div>
    <div class="b-card reveal" style="--d:.08s">
      <div class="b-icon">🎯</div><div><h3>5 персон</h3>
      <p>Поведенческие сегменты с привычками, устройствами и готовностью платить.</p></div>
    </div>
    <div class="b-card green reveal">
      <div class="b-icon">📣</div><div><h3>Медиаплан</h3>
      <p>Жанр × устройство × время. Готовый план для Free-аудитории.</p></div>
    </div>
    <div class="b-card reveal" style="--d:.08s">
      <div class="b-icon">🗓</div><div><h3>1957–2020</h3>
      <p>Любое окно годов: жанры, энергия, артисты, ретро-плейлисты.</p></div>
    </div>
    <div class="b-card wide reveal" style="--d:.14s">
      <div><div class="b-icon">🤖</div><h3>Честный ML</h3>
      <p>Жанр по звучанию — __ACC__% accuracy против __BASE__% baseline.
         Хит-модель — ROC-AUC __AUC__. Ограничения открыты, а не спрятаны.</p></div>
      <div class="big" style="margin-top:24px">__ACC__% <span style="color:#a1a1a6">vs</span> __BASE__%</div>
    </div>
  </div>
</div></section>

<section class="section demo" id="demo"><div class="wrap">
  <div class="demo-grid">
    <div class="reveal">
      <span class="eyebrow light">Интерактив</span>
      <h2>Покрутите трек.<br>Увидите шансы.</h2>
      <p class="sub">Это не скриншот. Ползунки отправляют запрос в настоящую
        модель `/ar-score`; если API недоступен — работает локальная эвристика.
        Попробуйте сделать «поп-хит» и «атмосферу».</p>
      <p class="tiny" style="color:#86868b;margin-top:26px">Полный разбор — во вкладке
        «A&amp;R» дашборда: перцентили, похожие хиты, советы по признакам.</p>
    </div>
    <div class="demo-card reveal" style="--d:.1s">
      <span class="demo-badge" id="arMode"><i></i>Демо-режим · эвристика</span>
      <div class="demo-row">
        <div class="control">
          <label for="arGenre">Жанр</label>
          <select id="arGenre">
            <option value="pop">pop</option><option value="rap">rap</option>
            <option value="rock">rock</option><option value="latin">latin</option>
            <option value="r&b">r&amp;b</option><option value="edm">edm</option>
          </select>
        </div>
        <div class="control">
          <label for="arTempo">Темп <output id="outTempo">118 BPM</output></label>
          <input id="arTempo" type="range" min="60" max="200" step="1" value="118">
        </div>
      </div>
      <div class="control">
        <label for="arEnergy">Энергия <output id="outEnergy">0.72</output></label>
        <input id="arEnergy" type="range" min="0" max="1" step="0.01" value="0.72">
      </div>
      <div class="control">
        <label for="arDance">Танцевальность <output id="outDance">0.66</output></label>
        <input id="arDance" type="range" min="0" max="1" step="0.01" value="0.66">
      </div>
      <div class="control">
        <label for="arValence">Настроение <output id="outValence">0.60</output></label>
        <input id="arValence" type="range" min="0" max="1" step="0.01" value="0.60">
      </div>
      <div class="control">
        <label for="arAcoustic">Акустичность <output id="outAcoustic">0.12</output></label>
        <input id="arAcoustic" type="range" min="0" max="1" step="0.01" value="0.12">
      </div>
      <div class="result">
        <div class="gauge" id="arGauge"><div><b id="arScore">57</b><span>AR-score</span></div></div>
        <div class="result-metrics">
          <div><span>Популярность</span><b id="arPop">48</b></div>
          <div><span>Вероятность хита</span><b id="arHit">14%</b></div>
          <div class="demo-verdict" id="arVerdict">Средний потенциал: есть точки роста.</div>
        </div>
        <div class="demo-advice" id="arAdvice"></div>
      </div>
    </div>
  </div>
</div></section>

<section class="section" id="hypotheses"><div class="wrap">
  <div class="section-head center reveal">
    <span class="eyebrow">Проверено, а не придумано</span>
    <h2>14 гипотез.<br>Честные вердикты.</h2>
    <p class="sub">Мы не прячем отрицательные результаты. «Нет данных» и
      «опровергается» экономят бюджет на ложных гипотезах — и показывают,
      где заканчиваются данные и начинаются допущения.</p>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px">
    __HYP_CARDS__
  </div>
  <p class="tiny" style="text-align:center;color:#86868b;margin-top:26px">
    Полный разбор — вкладка «Гипотезы» в дашборде и reports/hypotheses.md.
    Внешние кросс-платформенные наборы синтетические: только направление,
    не рыночная статистика.
  </p>
</div></section>

<section class="section alt" id="personas"><div class="wrap">
  <div class="persona-head reveal">
    <div>
      <span class="eyebrow">Персоны</span>
      <h2>Пять персон вместо<br>«18–34, город».</h2>
      <p class="sub" style="margin:16px 0 0">KMeans по поведению, k=5,
        silhouette __SILHOUETTE__. Демография — описание, а не драйвер:
        вкус внутри групп почти одинаковый.</p>
    </div>
    <div class="car-btns">
      <button class="car-btn" data-dir="-1" aria-label="Назад">←</button>
      <button class="car-btn" data-dir="1" aria-label="Вперёд">→</button>
    </div>
  </div>
  <div class="persona-track" id="personaTrack">__PERSONA_CARDS__</div>
  <div class="testimonial">
    <div class="quote reveal">«Бесплатная аудитория — это Melody и мейнстрим,
      платная — заметно чаще Rock и Jazz. Апселл строить на джазе и роке:
      там уже платят».<b>Инсайт из данных · Free vs Premium</b></div>
    <div class="quote reveal" style="--d:.08s">«Демография почти не предсказывает
      вкус: модель по анкете даёт __ACC__% против __BASE__% baseline. Это
      аргумент против таргетинга “по возрасту”».<b>ML-вывод · честно</b></div>
  </div>
</div></section>

<section class="section" id="pricing"><div class="wrap">
  <div class="pricing-head reveal">
    <div>
      <span class="eyebrow">Тарифы</span>
      <h2>Прозрачно.<br>Без сюрпризов.</h2>
      <p class="sub" style="margin:16px 0 0">Начните с демо-данных,
        масштабируйтесь на свои. Цена — за команду, без доплат за отчёты.</p>
    </div>
    <div class="billing" role="group" aria-label="Период оплаты">
      <button id="billingMonthly" class="active">Помесячно</button>
      <button id="billingYearly">За год · −20%</button>
    </div>
  </div>
  <div class="pricing">
    <div class="price reveal">
      <h3>Start</h3><div class="for">Для одного аналитика или небольшой команды</div>
      <div class="amount"><span class="price-amount" data-month="9900" data-year="7920">₽ 9 900<small> / мес</small></span></div>
      <div class="price-note">при оплате помесячно</div>
      <ul><li>Дашборд и все отчёты</li><li>5 персон аудитории</li>
        <li>A&amp;R до 100 треков/мес</li><li>Экспорт CSV / HTML</li></ul>
      <a class="btn outline" href="#demo">Выбрать Start</a>
    </div>
    <div class="price hot reveal" style="--d:.08s">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <h3>Pro</h3><span class="badge">Хит продаж</span></div>
      <div class="for">Для лейбла, бренда или медиа-команды</div>
      <div class="amount"><span class="price-amount" data-month="29900" data-year="23920">₽ 29 900<small> / мес</small></span></div>
      <div class="price-note">при оплате помесячно</div>
      <ul><li>Всё из Start</li><li>API и конструктор кампаний</li>
        <li>A&amp;R без лимита + похожие хиты</li><li>Приоритетная поддержка</li>
        <li>Ежемесячный инсайт-брифинг</li></ul>
      <a class="btn" href="#demo">Выбрать Pro</a>
    </div>
    <div class="price reveal" style="--d:.16s">
      <h3>Enterprise</h3><div class="for">Для сети лейблов и рекламных холдингов</div>
      <div class="amount">Индивидуально</div>
      <div class="price-note">смета за день</div>
      <ul><li>Всё из Pro</li><li>Свои данные и приватная модель</li>
        <li>SLA и on-premise / VPC</li><li>Кастомные отчёты и обучение</li>
        <li>Выделенный аналитик</li></ul>
      <a class="btn outline" href="mailto:hello@soundscout.example">Обсудить</a>
    </div>
  </div>
</div></section>

<section class="section alt" id="faq"><div class="wrap">
  <div class="section-head center reveal">
    <span class="eyebrow">FAQ</span>
    <h2>Честно о данных<br>и моделях.</h2>
  </div>
  <div class="faq">__FAQ__</div>
</div></section>

<section class="section"><div class="wrap">
  <div class="cta-box reveal">
    <span class="eyebrow light">Демо</span>
    <h2>Покажем SoundScout<br>на ваших вопросах.</h2>
    <p>30 минут: разберём аудиторию, соберём медиаплан и оценим один трек.
       Без презентации на 40 слайдов.</p>
    <div class="cta">
      <a class="btn" href="http://localhost:8501" target="_blank">Открыть дашборд</a>
      <a class="btn ghost" href="mailto:hello@soundscout.example">Запросить демо</a>
    </div>
    <p class="tiny" style="margin-top:22px;color:#86868b">Демо-стенд: дашборд
      localhost:8501 · API localhost:8000/docs · отчёт reports/report.html</p>
  </div>
</div></section>

<footer><div class="wrap">
  <div class="footer-grid">
    <div><div class="logo">Sound<i>Scout</i></div>
      <p class="tiny" style="margin-top:10px;max-width:260px">Аудиторная
        аналитика для музыки. MVP-концепт на открытых данных.</p></div>
    <div><h4>Продукт</h4><a href="#product">Возможности</a>
      <a href="#demo">A&amp;R демо</a><a href="#hypotheses">Гипотезы</a><a href="#personas">Персоны</a>
      <a href="#pricing">Тарифы</a></div>
    <div><h4>Ресурсы</h4><a href="reports/report.html">Отчёт</a>
      <a href="http://localhost:8000/docs" target="_blank">API</a>
      <a href="README.md">README</a><a href="docs/PITCH.md">Питч</a></div>
    <div><h4>Данные</h4><a href="docs/DATA_CARD.md">Data card</a>
      <a href="docs/MODEL_CARD.md">Model card</a>
      <a href="docs/ROADMAP.md">Roadmap</a></div>
  </div>
  <div class="footer-note">© 2026 SoundScout · Python, pandas, scikit-learn,
    Streamlit, FastAPI · Данные: открытый опрос слушателей и каталог
    TidyTuesday Spotify Songs. Не аффилировано со Spotify AB. Рекламные
    метрики — прокси, в опросе нет показов и кликов.</div>
</div></footer>

<button class="to-top" id="toTop" aria-label="Наверх">↑</button>
<script>__JS__</script>
</body></html>"""


def build() -> str:
    summary = json.loads((REPORTS / "product_summary.json").read_text(encoding="utf-8"))
    personas = json.loads((REPORTS / "personas.json").read_text(encoding="utf-8"))
    metrics = json.loads((REPORTS / "model_metrics.json").read_text(encoding="utf-8"))
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS, low_memory=False)

    fp = summary["free_vs_paid"]
    ad = summary["ads"]
    m = metrics["models"]
    acc = m["track_genre_classifier"]["scores"]["accuracy"]
    base = m["track_genre_classifier"]["scores"]["baseline_accuracy"]
    auc = m["track_hit_classifier"]["scores"]["roc_auc"]

    hyp_path = REPORTS / "hypotheses.json"
    hyp_cards = ""
    if hyp_path.exists():
        hyp_data = json.loads(hyp_path.read_text(encoding="utf-8"))
        emoji = {"Подтверждается": "✅", "Частично подтверждается": "🟡",
                 "Опровергается": "❌", "Нет данных": "⚪"}
        by_id = {h["id"]: h for h in hyp_data.get("hypotheses", [])}
        for hid in ("H01", "H06", "H14", "H10"):
            h = by_id.get(hid)
            if not h:
                continue
            accent = "#D64545" if h["verdict"] == "Опровергается" else (
                "#1DB954" if h["verdict"] == "Подтверждается" else "#B7791F")
            hyp_cards += f"""
    <article class="reveal" style="background:#f5f5f7;border-radius:22px;
      padding:24px;border:1px solid rgba(0,0,0,.05)">
      <div style="font-size:12px;font-weight:650;letter-spacing:.04em;
        text-transform:uppercase;color:{accent};margin-bottom:10px">
        {emoji.get(h['verdict'], '•')} {h['verdict']}</div>
      <h3 style="font-size:19px;letter-spacing:-.02em;margin:0 0 10px">
        {h['title']}</h3>
      <p style="font-size:13.5px;line-height:1.55;color:#6e6e73;margin:0">
        {h['metric']}</p>
      <div style="font-size:12px;color:#86868b;margin-top:14px">{h['id']}</div>
    </article>"""

    real = users[users["genre_primary"].isin(ML_GENRES)]
    genre_share = (real["genre_primary"].value_counts(normalize=True) * 100).round(1)
    top_genre = str(genre_share.index[0])
    top_share = float(genre_share.iloc[0])

    persona_cards = []
    for i, p in enumerate(personas["personas"], start=1):
        persona_cards.append(f"""
      <article class="persona-card reveal" style="--d:{0.04 * i:.2f}s">
        <div class="rank">0{i} · {p['share_pct']}% выборки</div>
        <h3>{p['name']}</h3>
        <div class="genre">Топ-жанр · {p['top_genre']}</div>
        <div class="persona-size">{_fmt(p['size'])}</div>
        <div class="tiny">респондентов</div>
        <div class="persona-meta">
          <div>Оценка<b>{p['avg_rating']}</b></div>
          <div>Free<b>{p['free_share_pct']}%</b></div>
          <div>Готовы платить<b>{p['premium_willing_pct']}%</b></div>
        </div>
      </article>""")
    persona_cards = "".join(persona_cards)

    story = [
        ("01", "Персоны и сегменты", "50_personas.png",
         "Пять поведенческих сегментов вместо демографических корзин. "
         "Видно, как слушают, где и за что готовы платить.",
         ["KMeans по привычкам, k=5",
          "Демография — описание, не драйвер",
          "Готовность платить и Free-share в каждой персоне"]),
        ("02", "Free vs Premium", "44_free_vs_paid.png",
         "Кто на бесплатном, кто платит и чем отличаются вкусы. "
         "Готовая база для апселл-кампаний.",
         ["Жанровый lift внутри каждой группы",
          "Оценка рекомендаций и частота",
          "Jazz и Rock сильнее у платных"]),
        ("03", "Рекламный медиаплан", "46_ads.png",
         "Кому, на каком устройстве и в какое время показывать. "
         "Инвентарь, каналы и воронка конверсии в одном экране.",
         ["Free-тариф = рекламный инвентарь",
          "Жанры × устройства × время",
          "Риск ухода в Premium из инвентаря"]),
        ("04", "Динамика по годам", "45_years.png",
         "Любое окно 1957–2020: популярность, энергия, танцевальность, "
         "жанровый микс и топ-артисты.",
         ["Интерактивный слайдер годов",
          "Что изменилось внутри окна",
          "Основа для плейлистов-эпох"]),
    ]
    panels = []
    for i, (num, title, img, text, ticks) in enumerate(story):
        active = " active" if i == 0 else ""
        panels.append(f"""
      <article class="story-panel{active}" data-step="{i}" id="story-{i}">
        <div class="story-media">{_img(img)}</div>
        <div class="story-copy">
          <div class="story-kicker">{num} — {title}</div>
          <h3>{title}</h3><p>{text}</p>
          <ul class="ticks">{''.join(f'<li>{t}</li>' for t in ticks)}</ul>
        </div>
      </article>""")
    story_panels = "".join(panels)

    faq_items = [
        ("Это официальные данные Spotify?",
         "Нет. Это открытый опрос слушателей (28 546 анкет) и независимый "
         "каталог треков (28 352 трека). Мы не утверждаем, что выборка "
         "репрезентативна для всех пользователей Spotify; продукт показывает "
         "метод и масштабируется на данные клиента."),
        ("Откуда рекламные метрики, если в опросе нет рекламы?",
         "Используем честные прокси: Free-тариф — рекламный инвентарь, каналы "
         "обнаружения музыки — возможные плейсменты, готовность платить — риск "
         "ухода из инвентаря. Показы и клики подключаются в Enterprise."),
        ("Насколько точны модели?",
         f"Жанр по звучанию — {acc:.0%} accuracy (baseline {base:.0%}). "
         f"Хит/не хит — ROC-AUC {auc:.2f}. Вкус по анкете почти не предсказуем "
         "(accuracy ≈ baseline) — говорим об этом прямо."),
        ("Можно подключить свои данные?",
         "Да, в Enterprise: тот же пайплайн (очистка → EDA → модели → отчёты) "
         "запускается на выгрузке клиента, модель и отчёты остаются в контуре "
         "клиента."),
        ("Сколько занимает внедрение?",
         "Start и Pro — доступ в день оплаты. Enterprise со своими данными — "
         "2–4 недели: аудит данных, обучение, настройка отчётов и обучение команды."),
    ]
    faq = "".join(
        f'<div class="faq-item"><button class="faq-q" aria-expanded="false">'
        f'{q}<i>+</i></button><div class="faq-a"><p>{a}</p></div></div>'
        for q, a in faq_items
    )

    html = TEMPLATE
    replacements = {
        "__CSS__": CSS,
        "__JS__": JS,
        "__TOP_GENRE__": top_genre,
        "__TOP_GENRE_SHARE__": f"{top_share:.1f}",
        "__FREE_SHARE__": f"{ad['free_share_pct']}",
        "__AUC__": f"{auc:.2f}",
        "__ACC__": f"{acc * 100:.0f}",
        "__BASE__": f"{base * 100:.0f}",
        "__SILHOUETTE__": str(personas["silhouette"]),
        "__N_USERS__": str(len(users)),
        "__N_TRACKS__": str(len(tracks)),
        "__HERO_IMG__": _img("40_top_genres.png", lazy=False),
        "__STORY_PANELS__": story_panels,
        "__PERSONA_CARDS__": persona_cards,
        "__HYP_CARDS__": hyp_cards,
        "__FAQ__": faq,
    }
    for key, value in replacements.items():
        html = html.replace(key, value)

    path = REPORTS.parent / "landing.html"
    path.write_text(html, encoding="utf-8")
    print(f"  landing -> {path}  ({len(html) / 1024:.0f} KB)")
    return str(path)


if __name__ == "__main__":
    ensure_dirs()
    build()
