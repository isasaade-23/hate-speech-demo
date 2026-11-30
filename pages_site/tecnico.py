"""Technical page (/tecnico): method, results, ablation, classifier and roadmap.
Content moved unchanged from the single-page streamlit_app.py."""

import streamlit as st

from site_common import (DEMO_REPO, DOCS, LAND_CSS, heatmap_html, html_block, ico, page_href,
                         render_footer, render_header, render_iframe, render_reveal,
                         render_support, render_tool, T, apply_theme)

apply_theme()
st.markdown(LAND_CSS, unsafe_allow_html=True)
lang = st.session_state.lang
t = T[lang]
# "Try it live" leaves the plain nav and becomes the header's primary action
render_header(t, lang, [(t["p_back"], page_href("./"))]
              + [(label, f"#{anchor}") for label, anchor in t["nav"] if anchor != "tool"],
              cta=(t["p_btn_try"], "#tool"))

# --------------------------------------------------------------------------- landing
_step_icons = ["i-layers", "i-shield", "i-cpu", "i-chart", "i-send"]
_steps_html = ""
for i, (title, body) in enumerate(t["steps"]):
    icon = ico(_step_icons[i])
    if i == 4:
        _steps_html += (
            f'<article class="ship reveal"><span class="n">{icon} 05</span>'
            f'<h3>{title}</h3><p>{body}</p></article>'
        )
    else:
        _steps_html += (
            f'<article class="reveal"><span class="n">{icon} 0{i + 1}</span>'
            f'<h3>{title}</h3><p>{body}</p></article>'
        )

_r1 = "".join(f"<span>{m}</span>" for m in t["read1_models"])
_r2 = "".join(f"<span>{m}</span>" for m in t["read2_models"])
_techs = "".join(f'<span class="badge">{ico("i-net")} {x}</span>' for x in t["techs"])

# pipeline infographic: TEXT -> LANGUAGE -> MODEL -> VERDICT -> CONFIDENCE -> EXPLANATION
_pipe_html = ""
for i, (plabel, picon) in enumerate(t["pipe"]):
    lit = " lit" if i == 3 else ""
    if i:
        _pipe_html += '<span class="plink" role="presentation"></span>'
    _pipe_html += f'<span class="pnode{lit}">{ico(picon)}<b>{plabel}</b></span>'

# leaderboard table (best result per model, macro-F1, both policies) — backs the Results cards
_dec = (lambda s: s.replace(".", ",")) if lang == "pt" else (lambda s: s)
_v1tag = " · v1"
_lb_data = [
    (t["lb_demo"], "0.791", "0.756", "lbdemo"),
    (f"BERTimbau (PT){_v1tag}", "0.784", "0.835", "lbwin"),
    (f"twitter-XLM-R{_v1tag}", "0.749", "0.766", ""),
    (f"XLM-R multilingual{_v1tag}", "0.743", "0.764", ""),
    (f"BERTweet (EN){_v1tag}", "0.708", "0.753", ""),
]
_lb_rows = ""
for _name, _a, _b, _cls in _lb_data:
    _c = f' class="{_cls}"' if _cls else ""
    _lb_rows += f"<tr{_c}><td>{_name}</td><td>{_dec(_a)}</td><td>{_dec(_b)}</td></tr>"

st.markdown(
    html_block(f"""
<main class="land">
  <section aria-label="{t["eyebrow"]}">
    <div class="heroband">
      <div>
        <p class="brow anim d1">{t["eyebrow"]}</p>
        <h1 class="anim d2">{t["title"]} <span class="beta">Beta 2.0</span></h1>
        <p class="tag anim d3">{t["tag"]}</p>
        <div class="tick anim d4" role="presentation"></div>
      </div>
      <div class="heroart anim d3" role="img" aria-label="{t['art_cap']}">
        <svg viewBox="0 0 400 260" preserveAspectRatio="none" aria-hidden="true">
          <g class="ph ph-g">
            <g fill="none" stroke="#3D5A80" stroke-opacity=".22">
              <path d="M118 92 L260 154"/>
              <path d="M50 180 L118 92 L180 40 L318 62"/>
              <path d="M260 154 L330 210"/>
            </g>
            <g fill="#3D5A80" fill-opacity=".4">
              <circle cx="180" cy="40" r="3"/><circle cx="318" cy="62" r="2.4"/>
              <circle cx="50" cy="180" r="2.6"/><circle cx="330" cy="210" r="3"/>
            </g>
          </g>
          <g class="ph ph-v">
            <circle cx="152" cy="112" r="74" style="fill:rgba(61,90,128,.10);stroke:#3D5A80" stroke-opacity=".4"/>
            <circle cx="248" cy="112" r="74" style="fill:rgba(238,108,77,.10);stroke:#EE6C4D" stroke-opacity=".45"/>
            <path d="M200 49 A74 74 0 0 1 200 175 A74 74 0 0 1 200 49 Z" style="fill:rgba(238,108,77,.14)"/>
          </g>
          <g class="ph ph-c" fill="#EE6C4D">
            <circle cx="60" cy="60" r="2.4" fill-opacity=".7"/><circle cx="140" cy="30" r="1.8" fill="#3D5A80" fill-opacity=".55"/>
            <circle cx="230" cy="52" r="2.8" fill-opacity=".8"/><circle cx="330" cy="40" r="2" fill="#3D5A80" fill-opacity=".5"/>
            <circle cx="40" cy="150" r="2" fill="#3D5A80" fill-opacity=".5"/><circle cx="120" cy="200" r="2.6" fill-opacity=".7"/>
            <circle cx="210" cy="160" r="1.8" fill="#3D5A80" fill-opacity=".55"/><circle cx="300" cy="190" r="2.6" fill-opacity=".75"/>
            <circle cx="360" cy="120" r="2" fill="#3D5A80" fill-opacity=".5"/>
          </g>
        </svg>
        <span class="node en">EN</span>
        <span class="node pt">PT</span>
        <span class="fl f1" role="presentation"></span>
        <span class="fl f2" role="presentation"></span>
        <span class="fl f3" role="presentation"></span>
        <p class="cap">{t["art_cap"]}</p>
      </div>
    </div>

    <article class="hero anim d4">
      <div>
        <p class="klabel">{t["find_label"]}</p>
        <p class="kmain">{t["find_main"]}</p>
        <p class="ksub">{t["find_sub"]}</p>
      </div>
      <div class="knum"><div class="big">{t["find_num"]}</div><div class="cap">{t["find_cap"]}</div></div>
    </article>
  </section>

  <section id="how" class="lsec" aria-label="{t["how"]}">
    <h2 class="lt reveal">{t["how"]}</h2>
    <div class="mlist">{_steps_html}</div>
  </section>

  <section id="reads" class="lsec" aria-label="{t["reads_label"]}">
    <h2 class="lt reveal">{t["reads_label"]}</h2>
    <div class="rcols">
      <article class="reveal"><p class="rlab">{t["read1_sub"]}</p><h3>{t["read1_title"]}</h3>
        <p>{t["read1_body"]}</p><div class="ms">{_r1}</div></article>
      <article class="alt reveal"><p class="rlab">{t["read2_sub"]}</p><h3>{t["read2_title"]}</h3>
        <p>{t["read2_body"]}</p><div class="ms">{_r2}</div></article>
    </div>
    <div class="techs reveal"><span class="tl">{t["tech_label"]}</span>{_techs}</div>
  </section>

  <section id="results" class="lsec" aria-label="{t["results"]}">
    <h2 class="lt reveal">{t["results"]}</h2>
    <div class="stats">
      <div class="stat reveal"><div class="v">{t["num1_v"]}</div><div class="k">{t["num1_k"]}</div></div>
      <div class="stat alt reveal"><div class="v">{t["num2_v"]}</div><div class="k">{t["num2_k"]}</div></div>
      <div class="stat reveal"><div class="v">{t["num3_v"]}</div><div class="k">{t["num3_k"]}</div></div>
    </div>

    <p class="anote reveal" style="margin-bottom:12px">{t["lb_cap"]}</p>
    <div class="dtable reveal">
      <table>
        <thead><tr><th scope="col">{t["lb_model"]}</th><th scope="col">strict</th><th scope="col">broad</th></tr></thead>
        <tbody>{_lb_rows}</tbody>
      </table>
    </div>
  </section>

  <section class="lsec lsplit" aria-label="{t["diag_label"]}">
    <h2 class="lt reveal">{t["diag_label"]}</h2>
    <p class="lede reveal">{t["diag_body"]}</p>
  </section>

  <section class="lsec lsplit" aria-label="{t["abl_label"]}">
    <h2 class="lt reveal">{t["abl_label"]}</h2>
    <p class="lede reveal">{t["abl_sub"]}</p>
  </section>
</main>
"""),
    unsafe_allow_html=True,
)

# --------------------------------------------------------------- ablation heatmap (interactive)
render_iframe(heatmap_html(lang, st.session_state.dark), height=545)

st.markdown(
    html_block(f"""
<div class="land">
  <p class="anote reveal">{t["abl_foot"]}</p>

  <nav class="pbtns reveal" aria-label="project links">
    <a class="pbtn" href="{DOCS}" target="_blank">{ico("i-code")} {t["link_code"]}</a>
    <a class="pbtn ghost" href="{DOCS}" target="_blank">{ico("i-doc")} {t["link_docs"]}</a>
    <a class="pbtn ghost" href="{DEMO_REPO}" target="_blank">{ico("i-code")} {t["link_demo"]}</a>
  </nav>

  <section id="tool" class="lsec tryhead" aria-label="{t["cta"]}">
    <h2 class="lt reveal">{t["cta"]}</h2>
    <div class="pipe" aria-label="pipeline">{_pipe_html}</div>
  </section>
</div>
"""),
    unsafe_allow_html=True,
)

render_tool(t, lang)

# --------------------------------------------------------------------------- roadmap
_road_icons = ["i-target", "i-layers", "i-globe", "i-shield"]
_road_html = "".join(
    f'<article class="reveal"><span class="n">{ico(_road_icons[i])} 0{i + 1}</span>'
    f"<h3>{title}</h3><p>{body}</p></article>"
    for i, (title, body) in enumerate(t["road"])
)
st.markdown(
    html_block(
        f'<section class="land lsec" id="road" aria-label="{t["road_label"]}">'
        f'<h2 class="lt reveal">{t["road_label"]}</h2>'
        f'<div class="mlist">{_road_html}</div>'
        f"</section>"
    ),
    unsafe_allow_html=True,
)

render_support(t)
render_footer(t)
render_reveal()
