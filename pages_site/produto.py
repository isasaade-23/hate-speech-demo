"""Product page (/): the extension (coming soon, waitlist) and the classifier to try now."""

from pathlib import Path

import streamlit as st

from site_common import (KOFI, LAND_CSS, ORGS, T, WAITLIST, apply_theme, html_block, ico,
                         page_href, render_footer, render_header, render_reveal, render_tool)

_DEMO = Path(__file__).resolve().parent.parent / "assets" / "demo_extensao.mp4"

apply_theme()
st.markdown(LAND_CSS, unsafe_allow_html=True)
lang = st.session_state.lang
t = T[lang]
# "Try it now" leaves the plain nav and becomes the header's primary action
_nav = [(label, href) for label, href in t["p_nav"] if href != "#tool"]
render_header(t, lang, _nav + [(t["p_tech_nav"], page_href("tecnico"))],
              cta=(t["p_btn_try"], "#tool"))

# ------------------------------------------------------------------ hero: text | demo video
_hero = f"""
<section class="land hero-l" aria-label="{t["p_title"]}">
  <p class="brow anim d1">{t["p_brow"]}</p>
  <h1 class="anim d2">{t["p_title"]} <span class="beta">Beta</span></h1>
  <p class="tag anim d3">{t["p_tag"]}</p>
  <div class="pbtns anim d4">
    <a class="pbtn" href="#wait" target="_self">{t["p_btn_wait"]}</a>
    <a class="pbtn ghost" href="#tool" target="_self">{t["p_btn_try"]}</a>
  </div>
  <p class="kmini anim d4">{ico("i-heart")} <a href="{KOFI}" target="_blank" rel="noopener">{t["p_kofi_mini"]}</a></p>
</section>
"""
if _DEMO.exists():
    _txt, _vid = st.columns([1, 1.12], gap="large", vertical_alignment="center")
    _txt.markdown(html_block(_hero), unsafe_allow_html=True)
    with _vid:
        st.video(str(_DEMO), autoplay=True, loop=True, muted=True)
        st.caption(t["p_demo_cap"])
else:
    st.markdown(html_block(_hero), unsafe_allow_html=True)

# ------------------------------------------------------------------ problem + features
_prob = "".join(
    f'<article class="reveal"><h3>{title}</h3><p>{body}</p></article>' for title, body in t["p_prob"]
)
(f1, b1), *_mid, (f5, b5) = t["p_feats"]
_list = "".join(f'<article class="reveal"><h3>{title}</h3><p>{body}</p></article>' for title, body in _mid)

st.markdown(
    html_block(f"""
<div class="land">
  <section class="lsec lsplit" aria-label="{t["p_prob_label"]}">
    <h2 class="lt reveal">{t["p_prob_label"]}</h2>
    <div class="prob">{_prob}</div>
  </section>

  <section id="what" class="lsec" aria-label="{t["p_what_label"]}">
    <h2 class="lt reveal">{t["p_what_label"]} <span class="beta">{t["p_soon"]}</span></h2>
    <div class="feat">
      <article class="f-main reveal"><h3>{f1}</h3><p>{b1}</p></article>
      <div class="f-list">{_list}</div>
      <article class="f-band reveal">{ico("i-shield")}<div><h3>{f5}</h3><p>{b5}</p></div></article>
    </div>
  </section>

  <section id="tool" class="lsec tryhead" aria-label="{t["p_try_label"]}">
    <h2 class="lt reveal">{t["p_try_label"]}</h2>
    <p class="lede reveal">{t["p_try_sub"]}</p>
  </section>
</div>
"""),
    unsafe_allow_html=True,
)

render_tool(t, lang)

# ------------------------------------------------------------------ before you use it + closing
_honest = "".join(f"<li>{x}</li>" for x in t["p_honest"])
st.markdown(
    html_block(f"""
<div class="land">
  <section class="lsec lsplit" aria-label="{t["p_honest_label"]}">
    <h2 class="lt reveal">{t["p_honest_label"]}</h2>
    <ul class="honest reveal">{_honest}</ul>
  </section>

  <div class="lsec close">
    <section id="wait" class="c-wait reveal" aria-label="{t["p_wait_label"]}">
      <h2 class="lt">{t["p_wait_label"]}</h2>
      <p>{t["p_wait_text"]}</p>
      <a class="pbtn" href="{WAITLIST}">{t["p_btn_wait"]}</a>
      <p class="org">{t["p_org_text"]}</p>
      <a class="pbtn ghost" href="{ORGS}">{t["p_org_btn"]}</a>
    </section>
    <section id="support" class="c-kofi reveal" aria-label="{t["support_label"]}">
      {ico("i-heart")}
      <h3>{t["p_kofi_label"]}</h3>
      <p>{t["p_kofi_text"]}</p>
      <a class="kofibtn" href="{KOFI}" target="_blank" rel="noopener">Ko-fi.com/ailuciola</a>
    </section>
  </div>

  <p class="techlink"><a href="{page_href("tecnico")}" target="_self">{t["p_tech_link"]}</a></p>
</div>
"""),
    unsafe_allow_html=True,
)

render_footer(t)
render_reveal()
