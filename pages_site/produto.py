"""Product page (/): the extension (coming soon, waitlist) and the classifier to try now."""

from pathlib import Path

import streamlit as st

from site_common import (KOFI, ORGS, T, WAITLIST, apply_theme, html_block, ico, page_href,
                         render_footer, render_header, render_reveal, render_support,
                         render_tool)

_DEMO = Path(__file__).resolve().parent.parent / "assets" / "demo_extensao.mp4"

apply_theme()
lang = st.session_state.lang
t = T[lang]
render_header(t, lang, t["p_nav"] + [(t["p_tech_nav"], page_href("tecnico"))])

_prob = "".join(
    f'<article class="step reveal"><h3>{title}</h3><p>{body}</p></article>'
    for title, body in t["p_prob"]
)
_feat_icons = ["i-msg", "i-search", "i-gauge", "i-check", "i-shield"]
_feats = "".join(
    f'<article class="step reveal"><span class="n">{ico(_feat_icons[i])}</span>'
    f"<h3>{title}</h3><p>{body}</p></article>"
    for i, (title, body) in enumerate(t["p_feats"])
)

st.markdown(
    html_block(f"""
<main class="land">
  <section aria-label="{t["p_title"]}">
    <p class="brow anim d1">{t["p_brow"]}</p>
    <h1 class="anim d2">{t["p_title"]} <span class="beta">Beta</span></h1>
    <p class="tag anim d3">{t["p_tag"]}</p>
    <div class="pbtns anim d4">
      <a class="pbtn" href="#wait" target="_self">{t["p_btn_wait"]}</a>
      <a class="pbtn ghost" href="#tool" target="_self">{t["p_btn_try"]}</a>
    </div>
    <p class="kmini anim d4">{ico("i-heart")} <a href="{KOFI}" target="_blank" rel="noopener">{t["p_kofi_mini"]}</a></p>
  </section>

  <section aria-label="{t["p_prob_label"]}">
    <h2 class="seclabel reveal">{ico("i-alert")} {t["p_prob_label"]}</h2>
    <div class="steps two">{_prob}</div>
  </section>

  <section id="what" aria-label="{t["p_what_label"]}">
    <h2 class="seclabel reveal">{ico("i-fly")} {t["p_what_label"]} <span class="beta">{t["p_soon"]}</span></h2>
    <div class="steps three">{_feats}</div>
  </section>
</main>
"""),
    unsafe_allow_html=True,
)

if _DEMO.exists():
    _, _mid, _ = st.columns([1, 6, 1])
    with _mid:
        st.video(str(_DEMO), autoplay=True, loop=True, muted=True)
        st.caption(t["p_demo_cap"])

st.markdown(
    html_block(f"""
<main class="land">
  <div class="cta reveal" id="tool">
    <h2 class="go">{ico("i-fly")} {t["p_try_label"]}</h2>
    <p class="tag" style="margin:8px auto 0">{t["p_try_sub"]}</p>
  </div>
</main>
"""),
    unsafe_allow_html=True,
)

render_tool(t, lang)

_honest = "".join(f"<li>{x}</li>" for x in t["p_honest"])
st.markdown(
    html_block(f"""
<div class="land">
  <section aria-label="{t["p_honest_label"]}">
    <h2 class="seclabel reveal">{ico("i-info")} {t["p_honest_label"]}</h2>
    <ul class="honest reveal">{_honest}</ul>
  </section>

  <section id="wait" aria-label="{t["p_wait_label"]}">
    <h2 class="seclabel reveal">{ico("i-send")} {t["p_wait_label"]}</h2>
    <div class="waitbox reveal">
      <p>{t["p_wait_text"]}</p>
      <a class="pbtn" href="{WAITLIST}">{t["p_btn_wait"]}</a>
      <p class="org">{t["p_org_text"]}</p>
      <a class="pbtn ghost" href="{ORGS}">{t["p_org_btn"]}</a>
    </div>
  </section>
</div>
"""),
    unsafe_allow_html=True,
)

render_support(t, big=True, text=t["p_kofi_text"], anchor="support")

st.markdown(
    f'<p class="techlink"><a href="{page_href("tecnico")}" target="_self">{t["p_tech_link"]}</a></p>',
    unsafe_allow_html=True,
)

render_footer(t)
render_reveal()
