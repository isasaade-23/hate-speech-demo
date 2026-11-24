"""Luciola site router: product page at / and technical page at /tecnico.

The pages live in pages_site/ and share site_common.py. Navigation is by links inside the
pages' own HTML, so the Streamlit sidebar stays hidden.

Research demo. Not a moderation verdict.
"""

import streamlit as st

st.set_page_config(page_title="Luciola · Bilingual Hate-Speech Classifier (EN/PT)",
                   page_icon="🔆", layout="wide")

st.navigation(
    [
        st.Page("pages_site/produto.py", title="Luciola", default=True),
        st.Page("pages_site/tecnico.py", title="Luciola · Technical", url_path="tecnico"),
    ],
    position="hidden",
).run()
