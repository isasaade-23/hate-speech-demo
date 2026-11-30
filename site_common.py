"""Shared pieces of the Luciola site: texts (EN/PT), design system, classifier, header,
classifier tool, Ko-fi box and license footer. Used by pages_site/produto.py and
pages_site/tecnico.py; streamlit_app.py only routes between them.

Research demo. Not a moderation verdict.
"""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path

os.environ.setdefault("HSC_ROOT", os.path.dirname(os.path.abspath(__file__)))

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from hsc.clean import clean_text  # noqa: E402
from hsc.inference import HateClassifier  # noqa: E402

MODEL_ID = "stack_strict_s42"
UNCERTAIN_MARGIN = 0.08  # |score - threshold| below this reads as "near the threshold"

REPO = "https://github.com/isasaade-23/hate-speech-nlp-en-pt"
DOCS = "https://isasaade-23.github.io/hate-speech-nlp-en-pt/"
DEMO_REPO = "https://github.com/isasaade-23/hate-speech-demo"
EXT_REPO = "https://github.com/isasaade-23/luciola-extension"
INTERP_URL = "https://christophm.github.io/interpretable-ml-book/limo.html"

CORAL = "#EE6C4D"
GREEN = "#1D9E75"
AMBER = "#F4A261"

# brand mark embedded as a data URI (Streamlit sanitizes inline <svg>; a CSS background survives)
_MARK_PATH = Path(__file__).parent / "assets" / "luciola-mark.svg"
MARK_URI = (
    "data:image/svg+xml;base64," + base64.b64encode(_MARK_PATH.read_bytes()).decode()
    if _MARK_PATH.exists()
    else ""
)

# dark-mode token override, injected when the user flips the switch
DARK_CSS = """
<style>
:root{
  --bg:#121a2b; --surface:#1b2740; --surface-2:#16223a; --bd:#38507a; --heading:#EAF0F8;
  --ink:#E4ECF6; --mute:#9DB0D2; --line:#2b3a56; --bone:#121a2b;
  /* accent tokens: the light-theme slate is near-invisible on a dark bg */
  --slate:#8FB3DE; --slate-deep:#2E4A7A;
  --danger:#FF8A6B; --success:#4FC79A; --warning:#F4B266;
  --shadow-1:0 2px 12px rgba(0,0,0,.35); --shadow-2:0 6px 24px rgba(0,0,0,.45);
}
html, body, .stApp{ background:#121a2b; }
.stApp{
  background-image:
    radial-gradient(420px 300px at 85% 4%, rgba(238,108,77,.05), transparent 70%),
    radial-gradient(360px 260px at 8% 30%, rgba(157,176,210,.05), transparent 70%),
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='780' height='780' viewBox='0 0 780 780'><g fill='none' stroke='%23ABC1E0' stroke-opacity='.05'><path d='M70 40 L150 130 L90 235'/><path d='M300 60 L430 30 L520 150 L610 120'/><path d='M700 260 L640 380 L720 470'/><path d='M120 380 L230 330 L260 460 L370 520'/><path d='M480 300 L560 420'/><path d='M40 600 L170 650 L240 590'/><path d='M400 640 L520 700 L650 620 L700 720'/><path d='M330 200 L300 320'/></g><g fill='%23ABC1E0' fill-opacity='.10'><circle cx='70' cy='40' r='1.8'/><circle cx='150' cy='130' r='2.4'/><circle cx='90' cy='235' r='1.5'/><circle cx='300' cy='60' r='2'/><circle cx='430' cy='30' r='1.5'/><circle cx='520' cy='150' r='2.6'/><circle cx='610' cy='120' r='1.6'/><circle cx='700' cy='260' r='1.5'/><circle cx='640' cy='380' r='2.2'/><circle cx='720' cy='470' r='1.6'/><circle cx='120' cy='380' r='1.5'/><circle cx='230' cy='330' r='2.4'/><circle cx='260' cy='460' r='1.6'/><circle cx='370' cy='520' r='2'/><circle cx='480' cy='300' r='1.5'/><circle cx='560' cy='420' r='2.2'/><circle cx='40' cy='600' r='1.6'/><circle cx='170' cy='650' r='2.4'/><circle cx='240' cy='590' r='1.5'/><circle cx='400' cy='640' r='1.6'/><circle cx='520' cy='700' r='2.2'/><circle cx='650' cy='620' r='1.5'/><circle cx='700' cy='720' r='1.8'/><circle cx='330' cy='200' r='1.6'/><circle cx='300' cy='320' r='2'/><circle cx='740' cy='60' r='1.4'/><circle cx='60' cy='300' r='2.2'/><circle cx='580' cy='560' r='1.5'/><circle cx='200' cy='740' r='1.8'/><circle cx='660' cy='40' r='1.5'/></g><g fill='%23EE6C4D' fill-opacity='.10'><circle cx='520' cy='150' r='1.3'/><circle cx='370' cy='520' r='1.2'/><circle cx='60' cy='300' r='1.1'/></g></svg>");
}
</style>
"""

# example texts are content (kept as-is); only the descriptor labels are translated
EXAMPLES = [
    {"key": "en_ok", "en": "EN friendly", "pt": "EN amigável",
     "text": "I love this community, everyone is so welcoming!"},
    {"key": "en_hate", "en": "EN hate", "pt": "EN ódio",
     "text": "i hate these faggots, they make me sick"},
    {"key": "pt_ok", "en": "PT friendly", "pt": "PT amigável",
     "text": "que vídeo incrível, parabéns pelo trabalho de vocês"},
    {"key": "pt_hate", "en": "PT hate", "pt": "PT ódio",
     "text": "essas mulheres são todas umas vadias nojentas, deviam apanhar"},
]

# --------------------------------------------------------------------------- i18n
T = {
    "en": {
        "eyebrow": "Research demo · EN / PT",
        "title": "Bilingual Hate-Speech Detection",
        "tag": "Knowing there is metal <b>changes nothing</b>. Knowing whether it is <b>a "
               "paperclip or a knife</b> changes the decision. A binary detector answers "
               "<b>only the first question</b>. Below is that detector, what it misses, and "
               "where the work goes next.",
        "nav": [("Method", "how"), ("How it reads", "reads"), ("Results", "results"),
                ("Classifier", "tool"), ("What's next", "road")],
        "skip": "Skip to the classifier",
        "repo_btn": "Code",
        "support_label": "Support",
        "support_text": "Like what we're building? Help us keep it going.",
        "find_label": "The finding",
        "find_main": "Beta 2.0, phase 2. Recall on hate rose from 0.55 to 0.74 overall, but "
                     "<b>that average is carried by English: 0.78 in English against 0.32 in "
                     "Portuguese</b>.",
        "find_sub": "The cause is measured and it is not the method: there is too little "
                    "licence-usable annotated data in Portuguese. Three TF-IDF models are stacked "
                    "by a meta model fit on validation only. The corpus doubled to 113,826 rows "
                    "across eight sources, including 41k synthetic examples written to fool "
                    "classifiers; a third of the test is adversarial, so scores are not comparable "
                    "to earlier versions. In the first study the transformers led by four points; "
                    "they await a re-run.",
        "find_num": "0.887", "find_cap": "ROC-AUC, strict",
        "how": "How it was built",
        "steps": [
            ("Harmonize", "Eight sources become one binary schema. Tweets in English and Portuguese, "
                          "web and Instagram comments in Portuguese, adversarial synthetic sentences in "
                          "English. Meme text stays out as an external test. Labels follow two "
                          "policies, strict and broad."),
            ("De-leak", "Exact and near-duplicate removal (MinHash/LSH) runs first. The group split "
                        "is frozen. No paraphrase crosses train and test."),
            ("Train", "Two regimes. The classical models learn from scratch on our labels, over "
                      "TF-IDF or SBERT features, on CPU. The transformers arrive pretrained on "
                      "billions of words and we fine-tune them on our labels, on Colab GPU."),
            ("Evaluate", "Macro-F1, paired McNemar with Holm, calibration (ECE), an identity-term "
                         "bias probe, cross-lingual transfer."),
            ("Ship", "Pareto picks a stacked ensemble of the three TF-IDF models. 32 MB, about "
                     "35 ms on CPU. It answers you below."),
        ],
        "reads_label": "How it reads text",
        "read1_title": "Word by word", "read1_sub": "bag-of-words",
        "read1_body": "It counts words and character patterns (bag-of-words, TF-IDF), with no "
                      "context beyond short windows. The classifier on top learns from scratch, only "
                      "from our labeled examples. In return it is fast, a few MB, and runs on any "
                      "CPU. This demo stacks the three of them.",
        "read1_models": ["Logistic Regression", "Linear SVM", "LightGBM"],
        "read2_title": "The whole sentence", "read2_sub": "contextual",
        "read2_body": "It reads the full sentence in context. These models were pretrained on "
                      "billions of words. We use the multilingual embeddings as they are and "
                      "fine-tune the transformers on our labels. That pretraining is where meaning "
                      "and cross-language transfer come from. It costs more and needs a GPU.",
        "read2_models": ["multilingual SBERT", "XLM-RoBERTa", "BERTimbau", "BERTweet"],
        "tech_label": "Built with",
        "techs": ["NLP", "multilingual EN/PT", "TF-IDF", "transformers", "McNemar + Holm",
                  "calibration", "bias probe"],
        "results": "Results",
        "num1_v": "0.887", "num1_k": "this demo, strict<br>(stacked ensemble, ROC-AUC)",
        "num2_v": "0.791", "num2_k": "this demo, strict<br>(stacked ensemble, macro-F1)",
        "num3_v": "0.32", "num3_k": "recall on hate, Portuguese<br>(0.78 in English)",
        "lb_model": "Model", "lb_demo": "Stacked ensemble (this demo)",
        "lb_cap": "Test macro-F1 per model. The transformer rows come from the v1 study on the "
                  "earlier corpus; the ensemble rows are Beta 2.0 phase 2 on corpus v5. The corpora "
                  "differ, so read them as two snapshots, not one race.",
        "diag_label": "Why the simple model holds up",
        "diag_body": "Hate detection here is largely lexical. The model's strongest cues are explicit "
                     "slurs and identity attacks in both languages, plus character patterns that catch "
                     "misspellings. That is why this small ensemble stayed within four points of the "
                     "transformers in the first study. It is also why removing stop words barely moves "
                     "the score, which points to the representation as the limit, not the classifier.",
        "totop": "Top",
        "link_code": "Code &amp; study", "link_docs": "Documentation", "link_demo": "Demo source",
        "cta": "Try it live",
        "pipe": [("Text", "i-msg"), ("Language", "i-globe"), ("Model", "i-cpu"),
                 ("Verdict", "i-target"), ("Confidence", "i-gauge"), ("Explanation", "i-search")],
        "art_cap": "some things sit closer to hate, others farther away",
        "panel_brow": "EN / PT · research demo",
        "panel_title": "Bilingual Hate-Speech Classifier",
        "panel_hint": "Type or pick an example, then press Classify. The verdict and its "
                      "probability show here.",
        "chat_you": "your text", "chat_bot": "Luciola",
        "state_hate": "Hate", "state_nothate": "Not hate",
        "state_uncertain": "near the threshold",
        "status_analyzing": "Analyzing...",
        "status_done": "Analysis complete",
        "status_err": "Enter some text first, then press Classify.",
        "meta_prob": "hate probability", "meta_thr": "threshold",
        "dist_label": "class distribution",
        "your_text": "Your text",
        "ex_label": "Examples",
        "placeholder": "Type English or Portuguese text...",
        "classify": "Classify",
        "exp_label": "Under the hood",
        "exp_model": "Model", "exp_model_v": "Stacked ensemble · 3× TF-IDF · strict · 32 MB",
        "exp_latency": "Latency", "exp_lang": "Detected language",
        "exp_thr": "Decision threshold", "exp_conf": "Confidence",
        "conf_high": "high", "conf_med": "medium", "conf_low": "low, near the threshold",
        "exp_terms": "Strongest cues in this text",
        "exp_toward": "pushes toward hate", "exp_away": "pushes away from hate",
        "exp_none": "No single feature stands out for this text.",
        "exp_help": "What is this graph?",
        "exp_note": "This graph is a representation of how the model reads your text, not a human "
                    "explanation of why a text is hateful. The served model is an ensemble; the "
                    "graph shows its linear member, whose prediction decomposes exactly into "
                    "feature contributions. Each word shows the sum of every word and character "
                    "feature inside it.",
        "exp_more": "Learn more:",
        "exp_more_book": "linear models in Interpretable ML (Molnar)",
        "exp_more_docs": "the study behind this demo",
        "disc": "<b>Responsible use.</b> This is not a moderation oracle. It carries the biases of "
                "its training data. An <a href=\"" + REPO + "/blob/main/methodology/pt_recall_x_vies.md\">"
                "identity-disclosure probe</a> (2026-08-24) found a Portuguese-only model variant "
                "over-flagging real non-hateful identity sentences by 34.0%, versus 13.7% for this "
                "model; that variant was blocked from release. It should support human review, not "
                "replace it. Implicit hate without slurs is where it fails most. Research and "
                "educational use only.",
        "seed_note": "This finding also seeds an independent evaluation of how AI assistants "
                     "respond to identity disclosure, proposed separately to external funders.",
        "road_label": "Where this is going",
        "road": [
            ("Portuguese recall",
             "In progress. The served model recovers 0.32 of the hate it is shown in Portuguese, "
             "against 0.78 in English. The replacement is already measured: twitter-XLM-R takes "
             "Portuguese recall to 0.51 and over-flags identity less than what runs today, 11.9% "
             "against 13.7%. What blocks it is size, 1.1 GB against the memory of this machine, "
             "not quality. The path is int8 quantisation."),
            ("Portuguese data anyone can use",
             "In progress. Trained only on sources that allow commercial use, Portuguese recall "
             "falls from 0.32 to 0.01, because those sources are all in English. We are producing "
             "the data in two ways. Translation: 499 of 500 permissive English texts retranslated with "
             "Gemini, with 2.0% broken output against 4.8% for MarianMT and 14.7% for Qwen on the "
             "same texts. Synthetic: 198 new Portuguese sentences, with a batch of 1,500 started and 498 done. "
             "Nothing enters training before blind human validation and an agreement check. "
             "<a href=\"" + DOCS + "\" target=\"_blank\" rel=\"noopener\">The pipeline is public</a>."),
            ("Audio and video",
             "Direction, not a promise. Livestreams, podcasts and campaign broadcasts are the "
             "blind spot of a tool that only reads text. Caption and transcript turn part of it "
             "back into text; what the image and the voice carry stays out of reach for now."),
            ("From extension to agent",
             "Direction. A browser extension already runs the linear member of the ensemble "
             "inside the browser, with no network access: "
             "<a href=\"" + EXT_REPO + "\" target=\"_blank\" rel=\"noopener\">try the beta</a>. "
             "Beyond it, an agentic form that protects the people most exposed instead of waiting "
             "to be asked, and that learns from the patterns it sees. Learning from use and "
             "keeping everything on the device pull against each other, and that choice is open."),
        ],
        "disc_code": "Code", "disc_docs": "Docs",
        "lic_label": "License",
        "lic_code": "<b>Code:</b> GNU AGPL-3.0. Free to use, study, modify and share. If you run a "
                    "modified version as a network service, its users are entitled to the source.",
        "lic_model": "<b>Model weights:</b> research and educational use only, not commercial. The "
                     "training-data licenses do not allow granting commercial rights downstream.",
        "lic_src": "Source of this app",
        "lic_terms": "Model terms",
        "contact_label": "Contact",
        "theme_dark": "Dark", "theme_light": "Light",
        "abl_label": "Stop words",
        "abl_sub": "Study on corpus v4. We removed prepositions, pronouns and articles from the word features and "
                   "retrained every classical model. Negations stayed. Hover a cell for the exact numbers.",
        "abl_foot": "Color is scaled within each metric so small gaps still show. Character n-grams "
                    "and IDF already down-weight function words. Removing stop words moves almost "
                    "nothing. Frozen group split, seed 42. Stop list in src/hsc/features/stopwords.py.",
    },
    "pt": {
        "eyebrow": "Demo de pesquisa · EN / PT",
        "title": "Detecção Bilíngue de Discurso de Ódio",
        "tag": "Saber que há metal <b>não muda nada</b>. Saber se é <b>um clipe ou uma faca</b> "
               "muda a decisão. Um detector binário responde <b>só à primeira pergunta</b>. "
               "Abaixo está esse detector, o que ele deixa passar, e para onde o trabalho vai.",
        "nav": [("Método", "how"), ("Como lê", "reads"), ("Resultados", "results"),
                ("Classificador", "tool"), ("O que vem", "road")],
        "skip": "Pular para o classificador",
        "repo_btn": "Código",
        "support_label": "Apoie",
        "support_text": "Gostou do nosso projeto? Nos ajude a continuar.",
        "find_label": "O achado",
        "find_main": "Beta 2.0, fase 2. O recall de ódio subiu de 0,55 para 0,74 no agregado, mas "
                     "<b>essa média é puxada pelo inglês: 0,78 em inglês contra 0,32 em "
                     "português</b>.",
        "find_sub": "A causa foi medida e não é o método: falta dado anotado em português com "
                    "licença utilizável. Três modelos TF-IDF são empilhados por um meta-modelo "
                    "ajustado só na validação. O corpus dobrou para 113.826 linhas em oito fontes, "
                    "incluindo 41 mil frases sintéticas escritas para enganar classificadores; um "
                    "terço do teste é adversarial, então as notas não se comparam com versões "
                    "anteriores. No primeiro estudo os transformers lideravam por quatro pontos; "
                    "aguardam re-treino.",
        "find_num": "0,887", "find_cap": "ROC-AUC, strict",
        "how": "Como foi construído",
        "steps": [
            ("Harmonizar", "Oito fontes viram um esquema binário. Tweets em inglês e português, "
                           "comentários web e do Instagram em português, frases sintéticas adversariais "
                           "em inglês. O texto de meme fica de fora como teste externo. Os rótulos "
                           "seguem duas políticas, strict e broad."),
            ("Anti-vazamento", "Primeiro remove duplicatas exatas e quase-duplicatas (MinHash/LSH). "
                               "O split por grupo é congelado. Nenhuma paráfrase cruza treino e teste."),
            ("Treinar", "Dois regimes. Os modelos clássicos aprendem do zero com os nossos rótulos, "
                        "sobre features TF-IDF ou SBERT, na CPU. Os transformers chegam pré-treinados "
                        "em bilhões de palavras e nós os ajustamos com os nossos rótulos, na GPU do Colab."),
            ("Avaliar", "Macro-F1, McNemar pareado com Holm, calibração (ECE), sonda de viés por "
                        "termo de identidade, transferência entre idiomas."),
            ("Publicar", "Pareto escolhe um ensemble empilhado dos três modelos TF-IDF. 32 MB, "
                         "cerca de 35 ms na CPU. É ele que responde abaixo."),
        ],
        "reads_label": "Como ela lê o texto",
        "read1_title": "Palavra por palavra", "read1_sub": "saco de palavras",
        "read1_body": "Conta palavras e padrões de caractere (saco de palavras, TF-IDF), sem contexto "
                      "além de janelas curtas. O classificador em cima aprende do zero, só com os nossos "
                      "exemplos rotulados. Em troca, é rápido, ocupa poucos MB e roda em qualquer "
                      "CPU. Este demo empilha os três.",
        "read1_models": ["Logistic Regression", "Linear SVM", "LightGBM"],
        "read2_title": "A frase inteira", "read2_sub": "contextual",
        "read2_body": "Lê a frase inteira em contexto. Esses modelos foram pré-treinados em bilhões de "
                      "palavras. Usamos os embeddings multilíngues como estão e ajustamos os transformers "
                      "com os nossos rótulos. É desse pré-treino que vêm o sentido e a transferência entre "
                      "idiomas. Custa mais e precisa de GPU.",
        "read2_models": ["multilingual SBERT", "XLM-RoBERTa", "BERTimbau", "BERTweet"],
        "tech_label": "Feito com",
        "techs": ["NLP", "multilíngue EN/PT", "TF-IDF", "transformers", "McNemar + Holm",
                  "calibração", "sonda de viés"],
        "results": "Resultados",
        "num1_v": "0,887", "num1_k": "este demo, strict<br>(ensemble empilhado, ROC-AUC)",
        "num2_v": "0,791", "num2_k": "este demo, strict<br>(ensemble empilhado, macro-F1)",
        "num3_v": "0,32", "num3_k": "recall de ódio, português<br>(0,78 em inglês)",
        "lb_model": "Modelo", "lb_demo": "Ensemble empilhado (este demo)",
        "lb_cap": "Macro-F1 no teste, por modelo. As linhas de transformer vêm do estudo v1 no "
                  "corpus anterior; as do ensemble são a Beta 2.0 fase 2 no corpus v5. Os corpora "
                  "diferem, então leia como duas fotos, não uma corrida.",
        "diag_label": "Por que o modelo simples se segura",
        "diag_body": "Detectar ódio aqui é, em boa parte, léxico. As pistas mais fortes do modelo são "
                     "palavrão e ataque de identidade nos dois idiomas, além de padrões de caractere que "
                     "pegam erros de escrita. Por isso este ensemble pequeno ficou a quatro pontos dos "
                     "transformers no primeiro estudo. E por isso remover palavras vazias quase não muda "
                     "a nota, o que aponta para a representação como o limite, não o classificador.",
        "totop": "Topo",
        "link_code": "Código &amp; estudo", "link_docs": "Documentação", "link_demo": "Código do demo",
        "cta": "Experimente ao vivo",
        "pipe": [("Texto", "i-msg"), ("Idioma", "i-globe"), ("Modelo", "i-cpu"),
                 ("Veredito", "i-target"), ("Confiança", "i-gauge"), ("Explicação", "i-search")],
        "art_cap": "o que está mais perto e o que está mais longe do ódio",
        "panel_brow": "EN / PT · demo de pesquisa",
        "panel_title": "Classificador Bilíngue de Discurso de Ódio",
        "panel_hint": "Digite ou escolha um exemplo e clique em Classificar. O veredito e a "
                      "probabilidade aparecem aqui.",
        "chat_you": "seu texto", "chat_bot": "Luciola",
        "state_hate": "Ódio", "state_nothate": "Não é ódio",
        "state_uncertain": "perto do limiar",
        "status_analyzing": "Analisando...",
        "status_done": "Análise concluída",
        "status_err": "Digite um texto primeiro e clique em Classificar.",
        "meta_prob": "probabilidade de ódio", "meta_thr": "limiar",
        "dist_label": "distribuição entre classes",
        "your_text": "Seu texto",
        "ex_label": "Exemplos",
        "placeholder": "Digite um texto em inglês ou português...",
        "classify": "Classificar",
        "exp_label": "Por dentro da predição",
        "exp_model": "Modelo", "exp_model_v": "Ensemble empilhado · 3× TF-IDF · strict · 32 MB",
        "exp_latency": "Latência", "exp_lang": "Idioma detectado",
        "exp_thr": "Limiar de decisão", "exp_conf": "Confiança",
        "conf_high": "alta", "conf_med": "média", "conf_low": "baixa, perto do limiar",
        "exp_terms": "Pistas mais fortes neste texto",
        "exp_toward": "empurra para ódio", "exp_away": "empurra para não-ódio",
        "exp_none": "Nenhuma feature isolada se destaca neste texto.",
        "exp_help": "O que é este gráfico?",
        "exp_note": "Este gráfico é uma representação de como o modelo lê o seu texto, não uma "
                    "explicação humana de por que um texto é odioso. O modelo servido é um "
                    "ensemble; o gráfico mostra o membro linear dele, cuja predição se decompõe "
                    "exatamente em contribuições de features. Cada palavra mostra a soma de todas "
                    "as features de palavra e de caractere dentro dela.",
        "exp_more": "Saiba mais:",
        "exp_more_book": "modelos lineares em Interpretable ML (Molnar)",
        "exp_more_docs": "o estudo por trás deste demo",
        "disc": "<b>Uso responsável.</b> Isto não é um oráculo de moderação. Carrega os vieses dos "
                "dados de treino. Uma <a href=\"" + REPO + "/blob/main/methodology/pt_recall_x_vies.md\">"
                "sonda de divulgação de identidade</a> (24/08/2026) achou uma variante só em "
                "português super-marcando frases reais e não odiosas de identidade em 34,0%, contra "
                "13,7% deste modelo; essa variante foi barrada antes de ir ao ar. Serve para apoiar a "
                "revisão humana, não para substituí-la. Falha mais no ódio implícito, sem palavrão. "
                "Uso apenas para pesquisa e educação.",
        "seed_note": "Esse achado também é a semente de uma avaliação independente de como "
                     "assistentes de IA respondem à divulgação de identidade, proposta "
                     "separadamente a financiadoras externas.",
        "road_label": "Para onde isto vai",
        "road": [
            ("Recall em português",
             "Em andamento. O modelo servido recupera 0,32 do ódio que vê em português, contra "
             "0,78 em inglês. A troca já está medida: o twitter-XLM-R leva o recall em português "
             "a 0,51 e super-marca identidade menos que o que está no ar, 11,9% contra 13,7%. O "
             "que trava é tamanho, 1,1 GB contra a memória desta máquina, não qualidade. O "
             "caminho é quantização int8."),
            ("Dado em português que qualquer um possa usar",
             "Em andamento. Treinado só com fontes que permitem uso comercial, o recall em "
             "português cai de 0,32 para 0,01, porque essas fontes estão todas em inglês. Estamos "
             "produzindo o dado de duas formas. Tradução: 499 de 500 textos em inglês de licença livre "
             "retraduzidos com o Gemini, com 2,0% de saída quebrada, contra 4,8% do MarianMT e "
             "14,7% do Qwen nos mesmos textos. Sintético: 198 frases novas em português, com um "
             "lote de 1.500 iniciado, com 498 prontos.Nada entra no treino antes da validação humana cega e "
             "da checagem de concordância. "
             "<a href=\"" + DOCS + "\" target=\"_blank\" rel=\"noopener\">O pipeline é público</a>."),
            ("Áudio e vídeo",
             "Direção, não promessa. Live, podcast e transmissão de campanha são o ponto cego de "
             "uma ferramenta que só lê texto. Legenda e transcrição devolvem parte disso a texto; "
             "o que a imagem e a voz carregam fica fora de alcance por enquanto."),
            ("Da extensão ao agente",
             "Direção. Uma extensão de navegador já roda o membro linear do ensemble dentro do "
             "navegador, sem acesso à rede: "
             "<a href=\"" + EXT_REPO + "\" target=\"_blank\" rel=\"noopener\">teste a beta</a>. "
             "Além dela, um formato agêntico que protege quem está mais exposto em vez de esperar "
             "ser chamado, e que aprende com os padrões que vê. Aprender com o uso e manter tudo "
             "no dispositivo puxam para lados opostos, e essa escolha está em aberto."),
        ],
        "disc_code": "Código", "disc_docs": "Docs",
        "lic_label": "Licença",
        "lic_code": "<b>Código:</b> GNU AGPL-3.0. Livre para usar, estudar, modificar e "
                    "compartilhar. Quem roda uma versão modificada como serviço de rede deve o "
                    "código-fonte a quem usa esse serviço.",
        "lic_model": "<b>Pesos do modelo:</b> uso em pesquisa e educação apenas, não comercial. As "
                     "licenças dos dados de treino não permitem conceder uso comercial adiante.",
        "lic_src": "Código deste app",
        "lic_terms": "Termos do modelo",
        "contact_label": "Contato",
        "theme_dark": "Escuro", "theme_light": "Claro",
        "abl_label": "Palavras vazias",
        "abl_sub": "Estudo no corpus v4. Removemos preposições, pronomes e artigos das features de palavra e retreinamos "
                   "cada modelo clássico. As negações ficaram. Passe o mouse numa célula para ver os números.",
        "abl_foot": "A cor é escalada dentro de cada métrica para que diferenças pequenas apareçam. "
                    "Os n-gramas de caractere e o IDF já reduzem o peso das palavras funcionais. "
                    "Remover palavras vazias quase não muda nada. Split por grupo congelado, seed 42. "
                    "Lista em src/hsc/features/stopwords.py.",
    },
}


# --------------------------------------------------------------- ablation heatmap
HEATMAP_TMPL = r"""<!doctype html><html><head><meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Lato:wght@400;700;900&display=swap');
*{box-sizing:border-box}
html,body{margin:0;background:transparent;font-family:'Lato',system-ui,sans-serif;color:__INK__}
.wrap{padding:2px 16px 14px 4px}
.seg{display:inline-flex;border:1px solid __BORDER__;border-radius:999px;overflow:hidden;margin:0 0 16px}
.seg button{font-family:inherit;font-size:12.5px;font-weight:800;letter-spacing:.6px;text-transform:uppercase;padding:8px 15px;border:none;border-right:1px solid __BORDER__;background:__CARD__;color:__INK__;cursor:pointer;transition:background .2s,color .2s}
.seg button:last-child{border-right:none}
.seg button[aria-pressed="true"]{background:__SEGON_BG__;color:__SEGON_TX__}
.seg button:focus-visible{outline:3px solid #EE6C4D;outline-offset:2px}
.card{background:__CARD__;border:1px solid __BORDER__;border-radius:14px;box-shadow:0 2px 12px rgba(31,48,80,.08);padding:14px 16px 12px;max-width:100%;overflow-x:auto}
.grid{display:grid;grid-template-columns:minmax(150px,1.5fr) repeat(3,1fr);gap:6px;min-width:470px}
.hcell{font-size:11px;font-weight:800;letter-spacing:1px;text-transform:uppercase;color:__MUTE__;padding:2px 6px 6px;align-self:end;text-align:center}
.hcell.corner{text-align:left}
.rlab{font-size:13.5px;font-weight:900;color:__INK__;padding:6px 8px;display:flex;flex-direction:column;justify-content:center;transition:color .2s}
.rlab .pol{font-size:10.5px;font-weight:800;letter-spacing:.5px;text-transform:uppercase;color:__POL__;margin-top:2px}
.cell{height:46px;display:flex;align-items:center;justify-content:center;font-family:'SFMono-Regular',Consolas,monospace;font-size:13.5px;font-weight:700;font-variant-numeric:tabular-nums;cursor:pointer;border:2px solid transparent;border-radius:8px;transition:background-color .4s ease,color .4s ease;animation:cellin .45s both}
.cell:hover{border-color:__BORDER__}
@keyframes cellin{from{opacity:0;transform:scale(.86)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){.cell{animation:none}}
.legend{display:flex;align-items:center;gap:10px;margin:12px 2px 0;font-size:11.5px;font-weight:700;color:__MUTE__}
.legbar{height:12px;width:130px;border:1px solid rgba(0,0,0,.15);border-radius:6px}
.take{margin:13px 2px 0;font-size:13px;color:__INK__;line-height:1.5;max-width:66ch}
.take b{color:#EE6C4D}
.tip{position:fixed;pointer-events:none;opacity:0;transform:translate(-50%,-100%);background:#1F3050;color:#fff;border:1px solid rgba(255,255,255,.4);border-radius:10px;box-shadow:0 6px 24px rgba(0,0,0,.35);padding:9px 12px;font-size:12.5px;z-index:30;min-width:180px;transition:opacity .08s}
.tip .tt{font-weight:900;font-size:12.5px;margin-bottom:5px}
.tip .tr{display:flex;justify-content:space-between;gap:16px;font-variant-numeric:tabular-nums;margin-top:3px}
.tip .k{color:#9DB0D2}
.tip .pos{color:#7FE0B0}.tip .neg{color:#FFA98C}.tip .z{color:#B9C6DE}
</style></head><body>
<div class="wrap">
  <div class="seg" role="group" aria-label="view">
    <button data-mode="base" aria-pressed="true">__T_BASE__</button>
    <button data-mode="nostop" aria-pressed="false">__T_NOSTOP__</button>
    <button data-mode="delta" aria-pressed="false">__T_DELTA__</button>
  </div>
  <div class="card"><div class="grid" id="grid"></div></div>
  <div class="legend" id="legend"></div>
  <div class="take" id="take"></div>
</div>
<div class="tip" id="tip" aria-hidden="true"></div>
<script>
const DATA=[
 {model:"LogReg",policy:"strict",f1:[0.7022,0.7062],auc:[0.8728,0.8717],rec:[0.4809,0.4369]},
 {model:"LogReg",policy:"broad",f1:[0.7577,0.7548],auc:[0.8446,0.8434],rec:[0.7024,0.6928]},
 {model:"LightGBM",policy:"strict",f1:[0.7065,0.6979],auc:[0.8604,0.8628],rec:[0.4965,0.5248]},
 {model:"LightGBM",policy:"broad",f1:[0.7463,0.7464],auc:[0.8338,0.8338],rec:[0.6701,0.6883]},
 {model:"SVM",policy:"strict",f1:[0.6949,0.6882],auc:[0.8549,0.8505],rec:[0.5206,0.4879]},
 {model:"SVM",policy:"broad",f1:[0.7269,0.7360],auc:[0.8203,0.8173],rec:[0.5581,0.6631]}
];
const METRICS=[{k:"f1",label:"macro-F1"},{k:"auc",label:"ROC-AUC"},{k:"rec",label:"__REC_LABEL__"}];
const LB={base:"__TT_BASE__",nostop:"__TT_NOSTOP__",delta:"__TT_DELTA__"};
const DELTA_FULL=0.04;
const RANGE={};
METRICS.forEach(function(m){var v=[];DATA.forEach(function(d){v.push(d[m.k][0],d[m.k][1])});RANGE[m.k]=[Math.min.apply(null,v),Math.max.apply(null,v)];});
var mode="base";
function clamp(x,a,b){return Math.max(a,Math.min(b,x))}
function lp(a,b,t){return [Math.round(a[0]+(b[0]-a[0])*t),Math.round(a[1]+(b[1]-a[1])*t),Math.round(a[2]+(b[2]-a[2])*t)]}
function seq(v,k){var r=RANGE[k];var t=r[1]>r[0]?(v-r[0])/(r[1]-r[0]):.5;return lp([__SEQLO__],[__SEQHI__],clamp(t,0,1))}
function dv(d){var t=clamp(d/DELTA_FULL,-1,1);return t>=0?lp([__DIVMID__],[29,158,117],t):lp([__DIVMID__],[238,108,77],-t)}
function css(c){return "rgb("+c[0]+","+c[1]+","+c[2]+")"}
function lum(c){return (0.2126*c[0]+0.7152*c[1]+0.0722*c[2])/255}
function fmt(v){return v.toFixed(3)}
function fmtD(d){return (d>=0?"+":"−")+Math.abs(d).toFixed(3)}
var grid=document.getElementById("grid"),tip=document.getElementById("tip");
function mkd(cls,txt){var d=document.createElement("div");d.className=cls;if(txt!=null)d.textContent=txt;return d}
grid.appendChild(mkd("hcell corner",""));
METRICS.forEach(function(m){grid.appendChild(mkd("hcell",m.label))});
var refs=[];
DATA.forEach(function(d,ri){
  var lab=mkd("rlab");lab.innerHTML='<span>'+d.model+'</span><span class="pol">'+d.policy+'</span>';lab.dataset.row=ri;grid.appendChild(lab);
  var rc=[];
  METRICS.forEach(function(m,ci){
    var c=mkd("cell");c.style.animationDelay=((ri*3+ci)*0.035)+"s";c.dataset.row=ri;
    c.addEventListener("mousemove",function(ev){showTip(ev,ri,m.k)});
    c.addEventListener("mouseenter",function(){setHi(ri,true)});
    c.addEventListener("mouseleave",function(){setHi(ri,false);hideTip()});
    grid.appendChild(c);rc.push(c);
  });
  refs.push(rc);
});
function setHi(ri,on){var ls=document.querySelectorAll(".rlab");for(var i=0;i<ls.length;i++){if(ls[i].dataset.row==ri)ls[i].style.color=on?"#EE6C4D":""}}
function paint(){
  DATA.forEach(function(d,ri){METRICS.forEach(function(m,ci){
    var c=refs[ri][ci],vs=d[m.k],col,txt,val;
    if(mode==="delta"){val=vs[1]-vs[0];col=dv(val);txt=fmtD(val)}
    else{val=mode==="base"?vs[0]:vs[1];col=seq(val,m.k);txt=fmt(val)}
    c.style.background=css(col);c.style.color=lum(col)<0.55?"#fff":"#1F3050";c.textContent=txt;
  })});
  var L=document.getElementById("legend");
  if(mode==="delta"){L.innerHTML='<span>__LEG_WORSE__</span><span class="legbar" style="background:linear-gradient(90deg,#EE6C4D,__MIDHEX__,#1D9E75)"></span><span>__LEG_BETTER__</span>'}
  else{L.innerHTML='<span>__LEG_LO__</span><span class="legbar" style="background:linear-gradient(90deg,__SEQLOHEX__,__SEQHIHEX__)"></span><span>__LEG_HI__</span>'}
  document.getElementById("take").innerHTML=mode==="delta"?"__TAKE_DELTA__":"__TAKE_VAL__";
}
function showTip(ev,ri,mk2){
  var d=DATA[ri],vs=d[mk2],delta=vs[1]-vs[0];
  var dc=Math.abs(delta)<0.001?"z":(delta>0?"pos":"neg");
  var ml=METRICS.filter(function(m){return m.k===mk2})[0].label;
  tip.innerHTML='<div class="tt">'+d.model+' · '+d.policy+' · '+ml+'</div>'+
    '<div class="tr"><span class="k">'+LB.base+'</span><span>'+fmt(vs[0])+'</span></div>'+
    '<div class="tr"><span class="k">'+LB.nostop+'</span><span>'+fmt(vs[1])+'</span></div>'+
    '<div class="tr"><span class="k">'+LB.delta+'</span><span class="'+dc+'">'+fmtD(delta)+'</span></div>';
  tip.style.opacity=1;tip.setAttribute("aria-hidden","false");
  tip.style.left=ev.clientX+"px";tip.style.top=(ev.clientY-14)+"px";
}
function hideTip(){tip.style.opacity=0;tip.setAttribute("aria-hidden","true")}
var btns=document.querySelectorAll(".seg button");
for(var bi=0;bi<btns.length;bi++){btns[bi].addEventListener("click",function(){
  mode=this.dataset.mode;
  for(var j=0;j<btns.length;j++){btns[j].setAttribute("aria-pressed",btns[j]===this?"true":"false")}
  paint();
})}
paint();
</script></body></html>"""

HM = {
    "en": {
        "T_BASE": "Baseline", "T_NOSTOP": "No stop words", "T_DELTA": "Difference",
        "TT_BASE": "Baseline", "TT_NOSTOP": "No stop words", "TT_DELTA": "Δ vs baseline",
        "REC_LABEL": "Recall (hate)",
        "LEG_LO": "lower", "LEG_HI": "higher", "LEG_WORSE": "worse", "LEG_BETTER": "better",
        "TAKE_VAL": "Deeper is a higher score. Switch between Baseline and No stop words. "
                    "<b>The colors barely move.</b>",
        "TAKE_DELTA": "Green is a gain, coral a loss, pale is no change. "
                      "<b>Almost every cell is pale.</b> Removing stop words does not move the models.",
    },
    "pt": {
        "T_BASE": "Base", "T_NOSTOP": "Sem stopwords", "T_DELTA": "Diferença",
        "TT_BASE": "Com stopwords", "TT_NOSTOP": "Sem stopwords", "TT_DELTA": "Δ vs base",
        "REC_LABEL": "Recall (ódio)",
        "LEG_LO": "menor", "LEG_HI": "maior", "LEG_WORSE": "pior", "LEG_BETTER": "melhor",
        "TAKE_VAL": "Mais escuro é nota mais alta. Alterne entre Base e Sem stopwords. "
                    "<b>As cores quase não mudam.</b>",
        "TAKE_DELTA": "Verde é ganho, coral é perda, claro é sem mudança. "
                      "<b>Quase toda célula está clara.</b> Remover palavras vazias não move os modelos.",
    },
}


HM_THEME = {
    False: {
        "INK": "#1F3050", "MUTE": "#6B7280", "POL": "#3D5A80",
        "CARD": "#ffffff", "BORDER": "#DAD2C7", "SHADOW": "#3D5A80",
        "SEGON_BG": "#1F3050", "SEGON_TX": "#ffffff",
        "SEQLO": "233,239,246", "SEQHI": "31,48,80", "DIVMID": "246,242,238",
        "SEQLOHEX": "#E9EFF6", "SEQHIHEX": "#1F3050", "MIDHEX": "#F6F2EE",
    },
    True: {
        "INK": "#EAF0F8", "MUTE": "#9DB0D2", "POL": "#9DB0D2",
        "CARD": "#1b2740", "BORDER": "#2b3a56", "SHADOW": "#24344f",
        "SEGON_BG": "#EAF0F8", "SEGON_TX": "#121a2b",
        "SEQLO": "38,52,80", "SEQHI": "171,193,224", "DIVMID": "27,39,64",
        "SEQLOHEX": "#263450", "SEQHIHEX": "#ABC1E0", "MIDHEX": "#1b2740",
    },
}


def heatmap_html(language: str, dark: bool = False) -> str:
    html = HEATMAP_TMPL
    for key, val in {**HM[language], **HM_THEME[bool(dark)]}.items():
        html = html.replace("__" + key + "__", val)
    return html


def html_block(markup: str) -> str:
    """Strip per-line indentation so st.markdown never reads nested HTML as a
    4-space markdown code block. Content lives inside tags, so this is safe."""
    return re.sub(r"(?m)^[ \t]+", "", markup)


def ico(name: str) -> str:
    """One icon family (outline, 2px stroke) rendered as CSS-mask spans so the color
    always follows currentColor in both themes. Streamlit sanitizes inline <svg>."""
    return f'<span class="ico {name}" aria-hidden="true"></span>'


def render_iframe(html: str, height: int) -> None:
    """Embed self-contained HTML+JS. Prefer st.iframe (current API); fall back to
    the deprecated components.html on older Streamlit."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=False)


_BUNDLE = Path(__file__).parent / "models" / MODEL_ID / "model.joblib"


@st.cache_resource
def load_classifier(bundle_mtime: float):
    # keyed by the bundle's mtime: Streamlit Cloud syncs new commits without a
    # process restart, and an unkeyed cache_resource would keep serving the old model
    return HateClassifier(MODEL_ID)


clf = load_classifier(_BUNDLE.stat().st_mtime if _BUNDLE.exists() else 0.0)
THRESHOLD_PCT = round(clf.threshold * 100, 1)  # single source of truth: the bundle


@st.cache_resource
def feature_names():
    return clf.vectorizer.get_feature_names_out()


def top_terms(raw_text: str, k: int = 6) -> list[tuple[str, float]]:
    """Exact linear attribution aggregated per word of the input text.

    Contribution of feature i is tfidf_i * coef_i. A single word spreads over
    many features (its word n-grams plus every char n-gram inside it), so
    ranking raw features surfaces stopwords whose signal sits in one feature
    while a slur's signal is diluted across dozens. Summing every feature's
    contribution into the word(s) it occurs in answers the question the reader
    is actually asking: which words in THIS text pushed the score. Features
    matching several words split their contribution equally among them.
    """
    coef = getattr(clf.estimator, "coef_", None)
    if coef is None:
        return []
    coef = coef.ravel()
    cleaned = clean_text(raw_text, clf._profile)
    X = clf.vectorizer.transform([cleaned])
    names = feature_names()
    raw_tokens = cleaned.lower().split()
    keys = [t.strip(".,;:!?\"'()[]") or t for t in raw_tokens]
    padded = [" " + t + " " for t in raw_tokens]
    agg: dict[str, float] = {}
    for i in X.nonzero()[1]:
        c = float(X[0, i] * coef[i])
        kind, gram = str(names[i]).split("__", 1)
        if kind == "word":
            words = gram.split()
            hits = {key for key, tok in zip(keys, raw_tokens)
                    if any(w in re.findall(r"\w+", tok) for w in words)}
        else:  # char_wb n-grams live inside space-padded words
            hits = {key for key, pad in zip(keys, padded) if gram in pad}
        for key in hits:
            agg[key] = agg.get(key, 0.0) + c / len(hits)
    ranked = sorted(agg.items(), key=lambda p: -abs(p[1]))
    return [(w, c) for w, c in ranked if len(w) >= 2 and abs(c) > 1e-6][:k]


# CSS of the design system (moved verbatim from streamlit_app.py)
SITE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lato:wght@300;400;700;900&display=swap');

:root{
  /* color tokens */
  --slate:#3D5A80; --slate-deep:#1F3050; --coral:#EE6C4D; --amber:#F4A261;
  --bg:#F6F2EE; --surface:#ffffff; --surface-2:#EFE9E0;
  --ink:#2B2B2B; --heading:#1F3050; --mute:#5D6673;
  --bd:#1F3050; --line:#DAD2C7;
  --primary:#EE6C4D; --danger:#B93A20; --success:#0F7A56; --warning:#8A5A10;
  --bone:#F6F2EE;
  /* spacing scale */
  --s1:4px; --s2:8px; --s3:16px; --s4:24px; --s5:32px; --s6:48px; --s7:64px; --s8:88px;
  /* shape + elevation */
  --r-card:14px; --r-pill:999px; --r-input:12px;
  --shadow-1:0 2px 12px rgba(31,48,80,.07);
  --shadow-2:0 8px 28px rgba(31,48,80,.13);
}

html, body, [class*="css"], .stApp { font-family:'Lato', sans-serif; }
.stApp { background:var(--bg); }
/* level 2: firefly-constellation texture, quiet enough to only appear when sought */
.stApp{
  background-image:
    radial-gradient(420px 300px at 85% 4%, rgba(238,108,77,.045), transparent 70%),
    radial-gradient(360px 260px at 8% 30%, rgba(61,90,128,.05), transparent 70%),
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='780' height='780' viewBox='0 0 780 780'><g fill='none' stroke='%233D5A80' stroke-opacity='.06'><path d='M70 40 L150 130 L90 235'/><path d='M300 60 L430 30 L520 150 L610 120'/><path d='M700 260 L640 380 L720 470'/><path d='M120 380 L230 330 L260 460 L370 520'/><path d='M480 300 L560 420'/><path d='M40 600 L170 650 L240 590'/><path d='M400 640 L520 700 L650 620 L700 720'/><path d='M330 200 L300 320'/></g><g fill='%233D5A80' fill-opacity='.12'><circle cx='70' cy='40' r='1.8'/><circle cx='150' cy='130' r='2.4'/><circle cx='90' cy='235' r='1.5'/><circle cx='300' cy='60' r='2'/><circle cx='430' cy='30' r='1.5'/><circle cx='520' cy='150' r='2.6'/><circle cx='610' cy='120' r='1.6'/><circle cx='700' cy='260' r='1.5'/><circle cx='640' cy='380' r='2.2'/><circle cx='720' cy='470' r='1.6'/><circle cx='120' cy='380' r='1.5'/><circle cx='230' cy='330' r='2.4'/><circle cx='260' cy='460' r='1.6'/><circle cx='370' cy='520' r='2'/><circle cx='480' cy='300' r='1.5'/><circle cx='560' cy='420' r='2.2'/><circle cx='40' cy='600' r='1.6'/><circle cx='170' cy='650' r='2.4'/><circle cx='240' cy='590' r='1.5'/><circle cx='400' cy='640' r='1.6'/><circle cx='520' cy='700' r='2.2'/><circle cx='650' cy='620' r='1.5'/><circle cx='700' cy='720' r='1.8'/><circle cx='330' cy='200' r='1.6'/><circle cx='300' cy='320' r='2'/><circle cx='740' cy='60' r='1.4'/><circle cx='60' cy='300' r='2.2'/><circle cx='580' cy='560' r='1.5'/><circle cx='200' cy='740' r='1.8'/><circle cx='660' cy='40' r='1.5'/></g><g fill='%23EE6C4D' fill-opacity='.12'><circle cx='520' cy='150' r='1.3'/><circle cx='370' cy='520' r='1.2'/><circle cx='60' cy='300' r='1.1'/></g></svg>");
}
header[data-testid="stHeader"]{ display:none; }
#MainMenu, footer, [data-testid="stToolbar"]{ display:none; }
.block-container{ padding-top:var(--s3); padding-bottom:var(--s5); max-width:1050px; }
[data-testid="stVerticalBlock"]{ gap:.5rem; }

/* icon family: outline, 2px stroke, colored via currentColor (CSS mask) */
.ico{ display:inline-block; width:15px; height:15px; background:currentColor; flex:none;
  vertical-align:-2px;
  -webkit-mask:var(--i) center/contain no-repeat; mask:var(--i) center/contain no-repeat; }
.i-fly{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><circle cx='12' cy='12' r='3'/><path d='M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.5 1.5M16.9 16.9l1.5 1.5M18.4 5.6l-1.5 1.5M7.1 16.9l-1.5 1.5'/></svg>");}
.i-globe{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><circle cx='12' cy='12' r='10'/><path d='M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z'/></svg>");}
.i-cpu{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><rect x='4' y='4' width='16' height='16' rx='2'/><rect x='9' y='9' width='6' height='6'/><path d='M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3'/></svg>");}
.i-gauge{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><path d='M12 14l4-4'/><path d='M3.34 19a10 10 0 1 1 17.32 0'/></svg>");}
.i-zap{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'><path d='M13 2L3 14h9l-1 8 10-12h-9l1-8z'/></svg>");}
.i-target{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2'><circle cx='12' cy='12' r='10'/><circle cx='12' cy='12' r='6'/><circle cx='12' cy='12' r='2'/></svg>");}
.i-search{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><circle cx='11' cy='11' r='8'/><path d='M21 21l-4.35-4.35'/></svg>");}
.i-alert{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/><path d='M12 9v4M12 17h.01'/></svg>");}
.i-check{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M22 11.08V12a10 10 0 1 1-5.93-9.14'/><path d='M22 4L12 14.01l-3-3'/></svg>");}
.i-msg{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'><path d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/></svg>");}
.i-book{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'><path d='M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z'/><path d='M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z'/></svg>");}
.i-net{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2'><circle cx='18' cy='5' r='3'/><circle cx='6' cy='12' r='3'/><circle cx='18' cy='19' r='3'/><path d='M8.59 13.51l6.83 3.98M15.41 6.51l-6.82 3.98'/></svg>");}
.i-chart{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><path d='M12 20V10M18 20V4M6 20v-4'/></svg>");}
.i-info{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><circle cx='12' cy='12' r='10'/><path d='M12 16v-4M12 8h.01'/></svg>");}
.i-code{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M16 18l6-6-6-6M8 6l-6 6 6 6'/></svg>");}
.i-github{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' fill='black'><path d='M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z'/></svg>");}
.i-heart{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.6l-1-1a5.5 5.5 0 0 0-7.8 7.8l1 1L12 21l7.8-7.8 1-1a5.5 5.5 0 0 0 0-7.6z'/></svg>");}
.i-doc{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'><path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><path d='M14 2v6h6M16 13H8M16 17H8'/></svg>");}
.i-layers{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'><path d='M12 2L2 7l10 5 10-5-10-5z'/><path d='M2 17l10 5 10-5M2 12l10 5 10-5'/></svg>");}
.i-shield{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'><path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/></svg>");}
.i-send{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'><path d='M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z'/></svg>");}
.i-type{--i:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'><path d='M4 7V4h16v3M9 20h6M12 4v16'/></svg>");}

/* typographic hierarchy */
.stApp h1{ font-size:clamp(34px,6vw,58px); font-weight:900; letter-spacing:-1.5px; line-height:1;
    color:var(--heading) !important; margin:0; }
h2.seclabel{ display:flex; align-items:center; gap:10px; font-size:12px; font-weight:800;
    letter-spacing:3px; text-transform:uppercase; color:var(--slate);
    margin:var(--s5) 0 var(--s3); border:none; padding:0; }
h2.seclabel .ico{ width:14px; height:14px; opacity:.9; }
h2.seclabel::after{ content:""; flex:1; height:1px;
    background:linear-gradient(90deg, var(--line), transparent 85%); }
h3{ color:var(--heading); margin:0; }
.body{ font-size:17px; color:var(--mute); line-height:1.6; }
.small{ font-size:12.5px; color:var(--mute); line-height:1.6; }
.label{ font-size:11px; font-weight:800; letter-spacing:2.5px; text-transform:uppercase; }

/* unconventional divider: three fireflies */
.dots{ display:flex; justify-content:center; gap:10px; margin:var(--s4) 0 0; }
.dots span{ width:5px; height:5px; border-radius:50%; background:var(--slate); opacity:.35; }
.dots span:nth-child(2){ background:var(--coral); opacity:.55;
    box-shadow:0 0 8px rgba(238,108,77,.5); }

/* accessibility */
html{ scroll-behavior:smooth; }
button:focus-visible, a:focus-visible, textarea:focus-visible, [role="button"]:focus-visible{
  outline:3px solid var(--primary) !important; outline-offset:2px; }
.skiplink{ position:absolute; left:-9999px; top:0; z-index:100; background:var(--slate-deep);
  color:#fff; padding:var(--s2) var(--s3); font-weight:800; text-decoration:none;
  border-radius:0 0 var(--r-input) 0; }
.skiplink:focus{ left:var(--s3); }

/* animations */
@keyframes fadeUp { from{ opacity:0; transform:translateY(18px); } to{ opacity:1; transform:none; } }
@keyframes revealFallback { to{ opacity:1; transform:none; } }
@keyframes glowIn { from{ opacity:0; filter:brightness(1.5); } to{ opacity:1; filter:none; } }
@keyframes pulse { 0%,100%{ opacity:.35; transform:scale(1); } 50%{ opacity:1; transform:scale(1.25); } }
@media (prefers-reduced-motion: no-preference){
  .anim{ animation:fadeUp .7s cubic-bezier(.2,.7,.2,1) both; }
  .d1{ animation-delay:.05s } .d2{ animation-delay:.14s } .d3{ animation-delay:.23s } .d4{ animation-delay:.32s }
  .reveal{ opacity:0; transform:translateY(30px) scale(.99);
           transition:opacity .5s ease, transform .62s cubic-bezier(.2,.75,.2,1);
           animation:revealFallback .4s ease 2.4s forwards; }
  .reveal.in{ opacity:1; transform:none; animation:none; }
  .steps .step:nth-child(2), .reads .readc:nth-child(2), .nums .numc:nth-child(2){ transition-delay:.08s; }
  .steps .step:nth-child(3), .nums .numc:nth-child(3){ transition-delay:.16s; }
  .steps .step:nth-child(4){ transition-delay:.24s; }
  .verdictwrap{ animation:glowIn .6s ease both; }
  .heroart .fl{ animation:pulse 3.2s ease-in-out infinite; }
  .heroart .fl.f2{ animation-delay:1.1s; } .heroart .fl.f3{ animation-delay:2.2s; }
  .lucload span{ animation:pulse 1.2s ease-in-out infinite; }
  .lucload span:nth-child(2){ animation-delay:.2s } .lucload span:nth-child(3){ animation-delay:.4s }
}

/* header */
.masthead{ display:flex; align-items:center; gap:var(--s3); }
.brandmark{ width:56px; height:56px; background-position:center; background-size:contain;
    background-repeat:no-repeat; flex:none;
    filter:drop-shadow(0 0 10px rgba(238,108,77,.25)); }
.brandtext{ display:flex; flex-direction:column; gap:3px; }
.brandname{ font-family:'Century Gothic','Questrial','Josefin Sans','Futura','Trebuchet MS',sans-serif;
            font-weight:300; font-size:31px; letter-spacing:1.5px; color:var(--heading); line-height:1; }
.brandslogan{ font-size:11px; font-weight:700; letter-spacing:2.5px; text-transform:uppercase; color:var(--coral); }
.headrule{ height:0; border-bottom:1px solid var(--line); margin:var(--s4) 0 var(--s4); }

/* section nav: sits above the masthead, light enough not to compete with it */
.secnav{ display:flex; flex-wrap:wrap; gap:var(--s3); margin:0 0 var(--s2); }
.secnav a{ text-decoration:none; font-size:12px; font-weight:800; letter-spacing:1.4px;
    text-transform:uppercase; color:var(--mute); padding-bottom:3px;
    border-bottom:2px solid transparent; transition:color .2s, border-color .2s; }
.secnav a:hover, .secnav a:focus-visible{ color:var(--heading); border-bottom-color:var(--coral); }
@media (max-width:460px){ .secnav{ gap:var(--s2); } .secnav a{ font-size:11px; letter-spacing:1px; }
    .repobtn .lbl{ display:none; } .repobtn{ padding:6px 10px; } }

/* back to top (anchor; no JS) */
.totop{ position:fixed; left:var(--s3); bottom:var(--s3); z-index:60; text-decoration:none; display:inline-flex;
        align-items:center; gap:7px; font-size:11px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase;
        color:var(--heading); background:var(--surface); border:1px solid var(--line);
        border-radius:var(--r-pill); box-shadow:var(--shadow-1); padding:9px 14px;
        transition:box-shadow .2s, border-color .2s; }
.totop:hover{ border-color:var(--coral); box-shadow:0 0 0 3px rgba(238,108,77,.15), var(--shadow-1); }
.totop .ar{ font-size:14px; line-height:1; }

/* metrics table */
.dtable{ background:var(--surface); border:1px solid var(--line); border-radius:var(--r-card);
    box-shadow:var(--shadow-1); overflow-x:auto; margin:0 0 var(--s2); }
.dtable table{ width:100%; border-collapse:collapse; font-size:13.5px; min-width:360px; }
.dtable th, .dtable td{ padding:10px var(--s3); text-align:right; border-bottom:1px solid var(--line); font-variant-numeric:tabular-nums; color:var(--ink); }
.dtable th:first-child, .dtable td:first-child{ text-align:left; }
.dtable td:first-child{ font-weight:800; color:var(--heading); }
.dtable thead th{ font-size:11px; letter-spacing:1px; text-transform:uppercase; color:var(--mute); border-bottom:2px solid var(--line); }
.dtable tbody tr:last-child td{ border-bottom:none; }
.dtable tbody tr.lbwin td{ color:var(--coral); font-weight:800; }
.dtable tbody tr.lbdemo td:first-child{ color:var(--slate); }

/* header controls: EN/PT as one sliding pill pair, theme toggle in the same family */
.st-key-lang_en button, .st-key-lang_pt button{
    box-shadow:none !important; text-transform:uppercase; letter-spacing:1px;
    font-weight:800 !important; padding:6px 0 !important; min-height:0 !important;
    border:1px solid var(--line) !important; }
.st-key-lang_en button[kind="secondary"], .st-key-lang_pt button[kind="secondary"]{
    background:var(--surface) !important; color:var(--heading) !important; }
.st-key-lang_en button{ border-radius:var(--r-pill) 0 0 var(--r-pill) !important; }
.st-key-lang_pt button{ border-radius:0 var(--r-pill) var(--r-pill) 0 !important; margin-left:-1px; }
.st-key-lang_en button[kind="primary"], .st-key-lang_pt button[kind="primary"]{
    background:var(--slate-deep) !important; border-color:var(--slate-deep) !important;
    box-shadow:inset 0 0 12px rgba(238,108,77,.35) !important; }
.st-key-dark_toggle button{ box-shadow:none !important; border:1px solid var(--line) !important;
    border-radius:var(--r-pill) !important;
    background:var(--surface) !important; color:var(--heading) !important; font-size:13px !important;
    font-weight:800 !important; padding:6px 4px !important; min-height:0 !important; }
a.repobtn, a.repobtn:link, a.repobtn:visited{ display:flex; align-items:center; justify-content:center;
    gap:8px; height:100%; min-height:38px; text-decoration:none !important; font-size:13.5px;
    font-weight:800; letter-spacing:1px; text-transform:uppercase; color:#fff !important;
    border-radius:999px; padding:8px 26px; white-space:nowrap;
    background:linear-gradient(90deg,var(--amber),var(--coral));
    box-shadow:0 0 0 1px rgba(255,255,255,.25) inset, 0 4px 18px rgba(238,108,77,.5);
    transition:box-shadow .2s, transform .2s; }
.repobtn:hover{ box-shadow:0 0 0 1px rgba(255,255,255,.35) inset, 0 0 0 3px rgba(238,108,77,.2),
    0 4px 22px rgba(238,108,77,.6); transform:translateY(-1px) scale(1.02); }
.repobtn .ico{ width:14px; height:14px; }

/* support / donation box: sits after the roadmap, before the footer */
.supportbox{ display:flex; flex-direction:column; align-items:center; text-align:center; gap:16px;
    background:var(--surface); border:1px solid var(--line); border-radius:var(--r-card);
    box-shadow:var(--shadow-1); padding:var(--s5) var(--s4); margin-top:var(--s4); }
.supportbox .ico{ width:28px; height:28px; color:var(--coral); }
.supportbox p{ margin:0; font-size:17px; font-weight:700; color:var(--heading); max-width:42ch; line-height:1.5; }
a.kofibtn, a.kofibtn:link, a.kofibtn:visited{ display:inline-flex; align-items:center; gap:8px;
    text-decoration:none !important; font-size:14px; font-weight:800; letter-spacing:.8px;
    text-transform:uppercase; color:#fff !important; border-radius:999px; padding:10px 28px;
    background:linear-gradient(90deg,var(--amber),var(--coral));
    box-shadow:0 0 0 1px rgba(255,255,255,.25) inset, 0 4px 18px rgba(238,108,77,.5);
    transition:box-shadow .2s, transform .2s; }
a.kofibtn:hover{ box-shadow:0 0 0 1px rgba(255,255,255,.35) inset, 0 0 0 3px rgba(238,108,77,.2),
    0 4px 22px rgba(238,108,77,.6); transform:translateY(-1px) scale(1.02); }

/* hero: two columns, message left + luciola art right */
.land{ margin:var(--s2) 0 var(--s2); }
.heroband{ display:grid; grid-template-columns:1.15fr .85fr; gap:var(--s4); align-items:center; }
@media (max-width:760px){ .heroband{ grid-template-columns:1fr; } }
.land .brow{ font-size:12px; font-weight:800; letter-spacing:3px; text-transform:uppercase; color:var(--coral); }
.land h1{ margin:12px 0 0; max-width:16ch; text-wrap:balance; }
.beta{ display:inline-block; vertical-align:top; margin-left:14px; font-size:13px; font-weight:900;
       letter-spacing:2px; text-transform:uppercase; color:#fff; background:var(--coral);
       border-radius:var(--r-pill); padding:4px 12px; box-shadow:0 0 16px rgba(238,108,77,.35); }
.land .tag{ font-size:17px; color:var(--mute); font-weight:400; max-width:52ch; margin:var(--s3) 0 0; line-height:1.6; }
.land .tag b{ color:var(--heading); font-weight:700; }
.land > section > p.tag{ max-width:none; }
.land .tick{ width:64px; height:5px; background:var(--coral); border-radius:var(--r-pill); margin:var(--s4) 0 0; }

/* luciola art: constellation panel, EN and PT as two connected lights */
.heroart{ position:relative; min-height:240px; border-radius:var(--r-card);
    background:
      radial-gradient(140px 100px at 30% 35%, rgba(238,108,77,.10), transparent 70%),
      radial-gradient(160px 120px at 72% 62%, rgba(61,90,128,.12), transparent 70%),
      var(--surface-2);
    border:1px solid var(--line); box-shadow:var(--shadow-1); overflow:hidden; }
.heroart svg{ position:absolute; inset:0; width:100%; height:100%; }
.heroart .node{ position:absolute; display:flex; align-items:center; justify-content:center;
    width:52px; height:52px; border-radius:50%; font-size:13px; font-weight:900;
    letter-spacing:1px; color:#fff; background:var(--slate-deep);
    box-shadow:0 0 0 5px rgba(61,90,128,.14), 0 0 22px rgba(238,108,77,.28); }
.heroart .node.en{ left:24%; top:28%; }
.heroart .node.pt{ left:60%; top:54%; background:var(--coral);
    box-shadow:0 0 0 5px rgba(238,108,77,.16), 0 0 22px rgba(238,108,77,.4); }
.heroart .fl{ position:absolute; width:6px; height:6px; border-radius:50%; background:var(--coral);
    box-shadow:0 0 10px rgba(238,108,77,.8); opacity:.6; }
.heroart .fl.f1{ left:12%; top:66%; } .heroart .fl.f2{ left:80%; top:22%; }
.heroart .fl.f3{ left:46%; top:12%; width:4px; height:4px; }
/* the mark comes alive: graph -> venn -> constellation -> graph (14s loop) */
.heroart .ph{ opacity:0; }
.heroart .ph-g{ opacity:1; }
.heroart .cap{ position:absolute; left:0; right:0; bottom:8px; margin:0; text-align:center;
    font-size:11px; font-weight:700; letter-spacing:1.2px; text-transform:uppercase;
    color:var(--mute); opacity:.85; }
@media (prefers-reduced-motion: no-preference){
  .heroart .ph-g{ animation:phg 14s ease-in-out infinite; }
  .heroart .ph-v{ animation:phv 14s ease-in-out infinite; }
  .heroart .ph-c{ animation:phc 14s ease-in-out infinite; }
  .heroart .node.en{ animation:nen 14s ease-in-out infinite; }
  .heroart .node.pt{ animation:npt 14s ease-in-out infinite; }
}
@keyframes phg{ 0%,24%{opacity:1} 34%,86%{opacity:0} 96%,100%{opacity:1} }
@keyframes phv{ 0%,28%{opacity:0} 38%,54%{opacity:1} 64%,100%{opacity:0} }
@keyframes phc{ 0%,58%{opacity:0} 68%,86%{opacity:1} 96%,100%{opacity:0} }
@keyframes nen{ 0%,24%{left:24%;top:28%} 38%,54%{left:27%;top:37%} 68%,86%{left:13%;top:17%} 96%,100%{left:24%;top:28%} }
@keyframes npt{ 0%,24%{left:60%;top:54%} 38%,54%{left:53%;top:37%} 68%,86%{left:76%;top:63%} 96%,100%{left:60%;top:54%} }

/* explanation term graph: nodes pulled toward the hate / not-hate poles */
.tgraph{ background:var(--surface); border:1px solid var(--line); border-radius:var(--r-card);
    padding:10px 12px 6px; }
.tgraph svg{ width:100%; height:auto; display:block; }
.tgraph text{ font-family:'SFMono-Regular',Consolas,monospace; font-size:11.5px; fill:var(--heading); }
.tgraph text.tp{ font-family:'Lato',sans-serif; font-size:10.5px; font-weight:800; letter-spacing:1.2px; }
.gscale{ display:flex; align-items:center; gap:10px; margin-top:var(--s2);
    font-size:11.5px; color:var(--mute); }
.gscale i{ flex:1; height:8px; border-radius:var(--r-pill); max-width:220px;
    background:linear-gradient(90deg, var(--success), var(--line), var(--danger)); }

/* the finding: elevated accent surface (kept as the one brutal signature) */
.hero{ margin:var(--s4) 0 0; background:linear-gradient(160deg,#243a63,#1F3050 60%,#16223d); color:#fff;
       border:1px solid #16223d; border-radius:var(--r-card); box-shadow:10px 10px 0 var(--coral);
       padding:var(--s4) 28px; display:grid; grid-template-columns:1fr auto;
       align-items:center; gap:var(--s4); }
@media (max-width:640px){ .hero{ grid-template-columns:1fr; }
  .hero .knum{ margin-left:0; text-align:left; } }
.hero .klabel{ font-size:11px; font-weight:800; letter-spacing:2.5px; text-transform:uppercase; color:var(--amber); }
.hero .kmain{ font-size:26px; font-weight:900; letter-spacing:-.5px; margin:6px 0 0; line-height:1.1; }
.hero .kmain b{ color:var(--coral); }
.hero .ksub{ font-size:14px; color:#B9C6DE; margin:var(--s2) 0 0; max-width:46ch; }
.hero .knum{ margin-left:auto; text-align:right; }
.hero .knum .big{ font-size:60px; font-weight:900; letter-spacing:-3px; line-height:1.05;
                  padding-bottom:3px; font-variant-numeric:tabular-nums;
                  background:linear-gradient(90deg,#F4A261,#EE6C4D); -webkit-background-clip:text;
                  background-clip:text; -webkit-text-fill-color:transparent; }
.hero .knum .cap{ font-size:11px; color:#9DB0D2; font-weight:700; letter-spacing:1px; text-transform:uppercase; }

/* method steps */
.steps{ display:grid; grid-template-columns:repeat(4,1fr); gap:var(--s3); }
@media (max-width:760px){ .steps{ grid-template-columns:repeat(2,1fr); } }
@media (max-width:460px){ .steps{ grid-template-columns:1fr; } }
.steps.three{ grid-template-columns:repeat(3,1fr); }
@media (max-width:760px){ .steps.three{ grid-template-columns:repeat(2,1fr); } }
@media (max-width:460px){ .steps.three{ grid-template-columns:1fr; } }
.steps.two{ grid-template-columns:repeat(2,1fr); }
@media (max-width:460px){ .steps.two{ grid-template-columns:1fr; } }
.step{ background:var(--surface); border:1px solid var(--line); border-radius:var(--r-card);
    box-shadow:var(--shadow-1); padding:var(--s3) var(--s3) 18px;
    transition:transform .2s, box-shadow .2s; }
.step:hover{ transform:translateY(-2px); box-shadow:var(--shadow-2); }
.step .n{ display:inline-flex; align-items:center; gap:7px; font-size:11px; font-weight:900;
    color:var(--slate); background:var(--surface-2); border-radius:var(--r-pill);
    padding:4px 11px; letter-spacing:1px; }
.step .n .ico{ width:12px; height:12px; }
.step h3{ font-size:16px; font-weight:900; margin:12px 0 6px; letter-spacing:-.2px;
    color:var(--heading) !important; }
.step p{ font-size:13px; color:var(--mute); line-height:1.55; margin:0; }
.step.coral .n{ background:rgba(238,108,77,.12); color:var(--danger); }
.step.coral h3{ color:var(--coral); }
.step.ship{ grid-column:1 / -1; display:flex; align-items:center; gap:var(--s4); padding:18px 20px; }
.step.ship .shiphead{ display:flex; align-items:center; gap:12px; flex:none; }
.step.ship h3{ margin:0; font-size:19px; }
.step.ship p{ font-size:14px; }
@media (max-width:460px){ .step.ship{ flex-direction:column; align-items:flex-start; gap:10px; } }

/* how it reads text */
.reads{ display:grid; grid-template-columns:1fr 1fr; gap:var(--s3); }
@media (max-width:620px){ .reads{ grid-template-columns:1fr; } }
.readc{ background:var(--surface); border:1px solid var(--line); border-radius:var(--r-card);
    box-shadow:var(--shadow-1); padding:22px; transition:transform .2s, box-shadow .2s; }
.readc:hover{ transform:translateY(-2px); box-shadow:var(--shadow-2); }
.readc.alt{ border-top:3px solid var(--coral); }
.readc .rlab{ font-size:11px; font-weight:800; letter-spacing:2px; text-transform:uppercase; color:var(--slate); }
.readc.alt .rlab{ color:var(--coral); }
.readc h3{ font-size:23px; font-weight:900; margin:5px 0 0; letter-spacing:-.5px;
    color:var(--heading) !important; }
.readc p{ font-size:13.5px; color:var(--ink); line-height:1.55; margin:12px 0 14px; }
.readc .ms{ display:flex; gap:7px; flex-wrap:wrap; }
.readc .ms span{ font-size:12px; font-weight:700; color:var(--heading); background:var(--surface-2);
    border-radius:var(--r-pill); padding:5px 12px; }
.readc.alt .ms span{ color:var(--danger); background:rgba(238,108,77,.10); }

/* tech badges */
.techs{ display:flex; gap:var(--s2); flex-wrap:wrap; align-items:center; margin:var(--s4) 0 0; }
.techs .tl{ font-size:11px; font-weight:800; letter-spacing:2px; text-transform:uppercase; color:var(--mute); margin-right:6px; }
.techs span.badge{ display:inline-flex; align-items:center; gap:6px; font-size:12px; font-weight:700;
    color:var(--slate); background:var(--surface); border:1px solid var(--line);
    border-radius:var(--r-pill); padding:5px 12px; }
.techs span.badge .ico{ width:12px; height:12px; }

/* results stats */
.nums{ display:grid; grid-template-columns:repeat(3,1fr); gap:var(--s3); }
@media (max-width:620px){ .nums{ grid-template-columns:1fr; } }
.numc{ background:linear-gradient(160deg,#243a63,#1F3050 70%); color:#fff; border-radius:var(--r-card);
    border:1px solid #16223d; box-shadow:var(--shadow-1); padding:20px 22px; }
.numc .v{ font-size:40px; font-weight:900; letter-spacing:-2px; line-height:1; font-variant-numeric:tabular-nums; }
.numc .k{ font-size:12.5px; color:#B9C6DE; font-weight:700; margin-top:var(--s2); line-height:1.4; }
.numc.alt{ background:var(--surface); color:var(--heading); border:1px solid var(--line); }
.numc.alt .k{ color:var(--mute); }

/* links */
.links{ display:grid; grid-template-columns:repeat(3,1fr); gap:var(--s3); margin:var(--s3) 0 0; }
@media (max-width:460px){ .links{ grid-template-columns:1fr; } }
.links a{ display:flex; align-items:center; justify-content:center; gap:9px; text-decoration:none;
          font-weight:800; font-size:13px; letter-spacing:.5px; text-transform:uppercase;
          padding:13px 20px; border:1px solid var(--line); border-radius:var(--r-pill);
          color:var(--heading); background:var(--surface); transition:box-shadow .2s, border-color .2s; }
.links a:hover{ border-color:var(--slate); box-shadow:var(--shadow-1); }
.links a.primary{ background:var(--coral); border-color:var(--coral); color:#fff;
          box-shadow:0 0 18px rgba(238,108,77,.35); }
.links a.primary:hover{ background:var(--slate-deep); border-color:var(--slate-deep); }

.anote{ font-size:12.5px; color:var(--mute); line-height:1.6; margin:var(--s3) 0 2px; max-width:none; }

/* pipeline infographic */
.pipe{ display:flex; align-items:stretch; gap:0; margin:var(--s4) 0 var(--s4); flex-wrap:nowrap; }
.pipe .pnode{ flex:1; display:flex; flex-direction:column; align-items:center; gap:8px;
    background:var(--surface); border:1px solid var(--line); border-radius:var(--r-card);
    padding:14px 8px; text-align:center; min-width:0; }
.pipe .pnode .ico{ width:18px; height:18px; color:var(--slate); }
.pipe .pnode b{ font-size:11px; font-weight:800; letter-spacing:1px; text-transform:uppercase; color:var(--heading); }
.pipe .pnode.lit{ border-color:rgba(238,108,77,.5); box-shadow:0 0 14px rgba(238,108,77,.18); }
.pipe .pnode.lit .ico{ color:var(--coral); }
.pipe .plink{ width:22px; flex:none; align-self:center; height:1px;
    background:linear-gradient(90deg, var(--line), var(--slate)); position:relative; }
.pipe .plink::after{ content:""; position:absolute; right:0; top:-2.5px; width:6px; height:6px;
    border-radius:50%; background:var(--slate); opacity:.6; }
@media (max-width:700px){
  .pipe{ flex-direction:column; align-items:stretch; }
  .pipe .plink{ width:1px; height:18px; align-self:center;
      background:linear-gradient(180deg, var(--line), var(--slate)); }
  .pipe .plink::after{ right:-2.5px; top:auto; bottom:0; }
}

.cta{ margin:var(--s5) 0 var(--s2); text-align:center; }
.cta .go{ display:inline-flex; align-items:center; gap:10px; font-size:13px; font-weight:800;
    letter-spacing:3px; text-transform:uppercase; color:var(--coral); border:none; margin:0; padding:0; }
.cta .go .ico{ width:15px; height:15px; }

/* ------------------------------------------------------------------ tool section */
.panel{ background:linear-gradient(160deg,#243a63,#1F3050 60%,#16223d); color:#fff;
        border:1px solid #16223d; border-radius:var(--r-card); box-shadow:var(--shadow-2);
        padding:var(--s4) 26px; min-height:400px; display:flex; flex-direction:column; }
.panel .brow{ font-size:11px; font-weight:800; letter-spacing:3px; text-transform:uppercase; color:var(--amber); }
.panel .ttl{ font-size:19px; font-weight:800; letter-spacing:-.3px; line-height:1.15; margin:var(--s2) 0 var(--s3); max-width:18ch; }
.panel .hint{ font-size:14px; color:#B9C6DE; font-weight:400; margin-top:auto; line-height:1.6; }
.panel.idle .hint{ margin-top:auto; }

/* one-turn chat: the analyzed text as a message, the verdict as Luciola's reply */
.bubble{ align-self:flex-end; max-width:92%; background:rgba(255,255,255,.09);
    border:1px solid rgba(255,255,255,.12); border-radius:14px 14px 4px 14px;
    padding:10px 14px; font-size:13.5px; line-height:1.5; color:#DCE5F2; }
.bubble .bl{ display:block; font-size:10px; font-weight:800; letter-spacing:1.5px;
    text-transform:uppercase; color:#9DB0D2; margin-bottom:3px; }
.replyhead{ display:flex; align-items:center; gap:8px; margin:var(--s3) 0 var(--s2);
    font-size:10px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase; color:#9DB0D2; }
.replyhead .ico{ width:13px; height:13px; color:var(--amber); }

/* verdict composition: seal + number + bars */
.verdictwrap{ display:flex; flex-direction:column; }
.verdict{ display:inline-flex; align-items:center; gap:9px; align-self:flex-start;
    font-size:14px; font-weight:900; letter-spacing:2px; text-transform:uppercase;
    color:#fff; background:rgba(255,255,255,.06); border:1px solid var(--vc);
    border-radius:var(--r-pill); padding:7px 16px;
    box-shadow:0 0 18px color-mix(in srgb, var(--vc) 45%, transparent); }
.verdict .ico{ width:15px; height:15px; color:var(--vc); }
.verdict .vword{ color:var(--vc); }
.verdict .near{ font-size:10px; font-weight:800; letter-spacing:1px; color:#F4B266;
    border-left:1px solid rgba(255,255,255,.25); padding-left:9px; text-transform:none; }
.panel .giant{ font-size:84px; font-weight:900; letter-spacing:-4px; line-height:.9;
    margin:var(--s3) 0 0; font-variant-numeric:tabular-nums; }
.panel .giant .u{ font-size:30px; font-weight:700; letter-spacing:-1px; color:#93A2C0; }
.panel .meter{ position:relative; height:8px; border-radius:var(--r-pill);
    background:rgba(255,255,255,.14); margin:16px 0 6px; overflow:visible; }
.panel .meter .fill{ height:100%; border-radius:var(--r-pill);
    background:linear-gradient(90deg, color-mix(in srgb, var(--vc) 55%, transparent), var(--vc)); }
.panel .meter .thr{ position:absolute; top:-4px; bottom:-4px; width:2px; background:#fff; opacity:.85; }
.panel .meta{ font-size:11.5px; color:#9DB0D2; font-weight:600; letter-spacing:.3px; }
/* class distribution: dual segmented bar */
.dist{ margin:var(--s3) 0 0; }
.dist .dl{ font-size:10px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase; color:#9DB0D2; margin-bottom:6px; }
.dist .dbar{ display:flex; height:14px; border-radius:var(--r-pill); overflow:hidden; }
.dist .dbar i{ display:block; height:100%; }
.dist .dlegend{ display:flex; justify-content:space-between; font-size:11px; color:#B9C6DE; margin-top:5px; font-variant-numeric:tabular-nums; }
.panel .status{ display:flex; align-items:center; gap:7px; font-size:12px; font-weight:800;
    letter-spacing:1px; text-transform:uppercase; color:#7FE0B0; margin-top:var(--s3); }
.panel .status .ico{ width:13px; height:13px; }
.panel.err .status{ color:#FFA98C; }
.lucload{ display:inline-flex; gap:6px; margin-top:var(--s3); }
.lucload span{ width:7px; height:7px; border-radius:50%; background:var(--amber);
    box-shadow:0 0 8px rgba(244,162,97,.7); opacity:.4; }

/* input card */
.st-key-input_card{ background:var(--surface); border:1px solid var(--line);
    border-radius:var(--r-card); box-shadow:var(--shadow-1); padding:var(--s4); }
.st-key-input_card .cardlabel{ display:flex; align-items:center; gap:8px; font-size:11px;
    font-weight:800; letter-spacing:2.5px; text-transform:uppercase; color:var(--mute); margin:0 0 12px; }
.st-key-input_card .cardlabel .ico{ width:13px; height:13px; color:var(--slate); }
.st-key-input_card .exlabel{ font-size:11px; font-weight:800; letter-spacing:1.5px;
    text-transform:uppercase; color:var(--slate); margin:0 0 6px; }
@media (min-width: 768px){
  [data-testid="stColumn"]:has(.st-key-input_card){ order: 2; }
}
.st-key-input_card .stButton button[kind="secondary"]{
    border-radius:var(--r-pill); border:1px solid var(--line); background:var(--surface);
    color:var(--heading); font-weight:700; font-size:12.5px; padding:6px 10px; box-shadow:none;
    transition:border-color .2s, box-shadow .2s; }
.st-key-input_card .stButton button[kind="secondary"]:hover{
    border-color:var(--coral); color:var(--danger);
    box-shadow:0 0 0 3px rgba(238,108,77,.12); background:var(--surface); }
.st-key-input_card .stTextArea{ margin-top:14px; }
.stButton button[kind="primary"]{
    border-radius:var(--r-pill); border:none; background:var(--slate-deep); color:#fff;
    font-weight:900; letter-spacing:1px; text-transform:uppercase;
    box-shadow:0 0 16px rgba(238,108,77,.25); padding:12px 24px;
    transition:background .2s, box-shadow .2s; }
.stButton button[kind="primary"]:hover{ background:var(--coral);
    box-shadow:0 0 22px rgba(238,108,77,.45); }
.stTextArea textarea{ border-radius:var(--r-input) !important; border:1px solid var(--line) !important;
    background:var(--surface) !important; color:var(--ink) !important;
    font-family:'Lato',sans-serif !important; font-size:15px !important; }
.stTextArea textarea::placeholder{ color:var(--mute) !important; opacity:.8; }
.stTextArea textarea:focus{ border-color:var(--coral) !important;
    box-shadow:0 0 0 3px rgba(238,108,77,.15) !important; }
.stSpinner > div{ border-top-color:var(--coral) !important; }

/* explainability: methodological surface, distinct from the verdict */
.explain{ background:var(--surface-2); border:1px solid var(--line); border-radius:var(--r-card);
          box-shadow:var(--shadow-1); padding:var(--s4); margin-top:var(--s3); }
.explain h3{ display:flex; align-items:center; gap:9px; font-size:12px; font-weight:800;
    letter-spacing:2.5px; text-transform:uppercase; color:var(--slate); margin:0 0 var(--s3); }
.explain h3 .ico{ width:14px; height:14px; }
.explain .facts{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
                 gap:var(--s2) var(--s4); margin:0 0 var(--s3); }
.explain .fact .fk{ display:flex; align-items:center; gap:6px; font-size:10.5px; font-weight:800;
    letter-spacing:1.5px; text-transform:uppercase; color:var(--mute); }
.explain .fact .fk .ico{ width:11px; height:11px; }
.explain .fact .fv{ font-size:14px; font-weight:700; color:var(--heading); font-variant-numeric:tabular-nums; margin-top:2px; }
.explain .fact .cdots{ display:inline-flex; gap:4px; margin-left:7px; vertical-align:1px; }
.explain .fact .cdots i{ width:7px; height:7px; border-radius:50%; background:var(--line); }
.explain .fact .cdots i.on{ background:var(--slate); box-shadow:0 0 6px rgba(61,90,128,.5); }
.explain .termlab{ font-size:10.5px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase;
                   color:var(--mute); margin:var(--s3) 0 var(--s2); }
.explain .terms{ display:flex; gap:var(--s2); flex-wrap:wrap; }
.explain .term{ position:relative; font-family:'SFMono-Regular',Consolas,monospace; font-size:13px;
    font-weight:700; white-space:pre; padding:6px 11px 9px; background:var(--surface);
    border:1px solid var(--line); border-radius:8px; overflow:hidden; }
.explain .term::after{ content:""; position:absolute; left:0; bottom:0; height:3px;
    width:var(--w,50%); background:currentColor; opacity:.55; }
.explain .term.up{ color:var(--danger); border-color:color-mix(in srgb, var(--danger) 45%, var(--line)); }
.explain .term.down{ color:var(--success); border-color:color-mix(in srgb, var(--success) 45%, var(--line)); }
.explain .legend{ font-size:11.5px; color:var(--mute); margin-top:var(--s2); }
.explain .legend .sw{ display:inline-block; width:9px; height:9px; border-radius:50%;
    vertical-align:middle; margin:0 5px 2px 12px; }
.explain .note{ font-size:12.5px; color:var(--mute); line-height:1.6; margin:var(--s3) 0 0; }
.explain .note .more a{ color:var(--slate); font-weight:700; text-decoration:underline;
    text-underline-offset:2px; }
.explain .ihelp{ display:inline-flex; align-items:center; vertical-align:-2px; margin-left:4px;
    opacity:.65; transition:opacity .15s; }
.explain .ihelp:hover{ opacity:1; }
.explain .ihelp .ico{ width:13px; height:13px; }

/* footer */
.sitefoot{ display:flex; align-items:flex-start; gap:12px; background:var(--surface);
    border:1px solid var(--line); border-left:4px solid var(--coral);
    border-radius:var(--r-card); box-shadow:var(--shadow-1);
    padding:var(--s3) 18px; font-size:13.5px; color:var(--mute); margin-top:var(--s3); line-height:1.6; }
.sitefoot .ico{ width:16px; height:16px; color:var(--coral); flex:none; margin-top:3px; }
.sitefoot b{ color:var(--heading); } .sitefoot a{ color:var(--slate); font-weight:700; }

/* license footer: plain text under the page, not a card (two grants, code and
   weights, stated apart because they differ) */
.licplain{ display:block; border-top:1px solid var(--line); padding:var(--s4) 2px 0; font-size:12.5px;
    color:var(--mute); margin-top:var(--s5); line-height:1.6; }
.licplain b{ color:var(--heading); }
.licplain .lictitle{ font-size:11px; font-weight:800; letter-spacing:2.5px;
    text-transform:uppercase; color:var(--slate); display:block; margin-bottom:6px; }
.licplain p{ margin:0 0 5px; }
.licplain .liclinks{ margin-top:8px; }
.licplain .liclinks a{ color:var(--slate); font-weight:700; text-decoration:underline;
    text-underline-offset:2px; margin-right:14px; }
"""

# --------------------------------------------------------------- product page (/)
KOFI = "https://ko-fi.com/ailuciola"
WAITLIST = "mailto:ai.luciola@gmail.com?subject=Waitlist"
ORGS = "mailto:ai.luciola@gmail.com?subject=Organizations"

T["en"].update({
    "p_nav": [("What it does", "#what"), ("Try it now", "#tool"), ("Waitlist", "#wait")],
    "p_tech_nav": "Technical details",
    "p_back": "← Product",
    "p_brow": "Browser extension · EN / PT",
    "p_title": "Hate speech, blurred before it reaches you",
    "p_tag": "Luciola reads live chats and comments in English and Portuguese and blurs the "
             "messages that look like hate. You decide what to reveal.",
    "p_btn_wait": "Join the waitlist",
    "p_btn_try": "Try it now",
    "p_kofi_mini": "Luciola is free. Ko-fi keeps it going.",
    "p_prob_label": "The problem",
    "p_prob": [
        ("Too fast to read", "Live chats and comment sections move faster than anyone can read them."),
        ("Moderation comes late", "By the time a message is removed, people have already seen it."),
    ],
    "p_what_label": "What the extension does",
    "p_soon": "Coming soon",
    "p_demo_cap": "Version 1.1 on a test page with made-up comments. The extension blurs the "
                  "messages above the threshold and shows their score, with a button to reveal them. "
                  "It does not delete anything.",
    "p_feats": [
        ("Blurs hate in YouTube live chat", "Each message is scored as it arrives. Those above "
                                            "the threshold stay blurred."),
        ("Checks any page", "One click scores the comments on the page you are reading."),
        ("Three sensitivity levels", "Blur only clear cases, or also the ones close to the line."),
        ("One click reveals", "A blurred message is still there. Click it to read it."),
        ("Nothing leaves your browser", "The extension runs the model on your device and sends "
                                        "no text to a server."),
    ],
    "p_try_label": "Try it now",
    "p_try_sub": "The classifier below runs on this site's server. Paste a message in English or "
                 "Portuguese, or pick an example.",
    "p_honest_label": "Before you use it",
    "p_honest": [
        "Luciola is in beta. It misses some hate and blurs some messages that are fine.",
        "It does not replace moderation or reporting on the platform.",
        "It is free for personal use, research and teaching.",
    ],
    "p_wait_label": "Waitlist",
    "p_wait_text": "The extension is not in any store yet. Write to us and we will let you know "
                   "when it is ready.",
    "p_org_text": "For organizations, talk to us.",
    "p_org_btn": "Talk to us",
    "p_kofi_label": "Support Luciola",
    "p_kofi_text": "Luciola has no ads and charges nothing. Contributions on Ko-fi keep the site "
                   "online and the work going.",
    "p_tech_link": "How the model was built, results and limits →",
})

T["pt"].update({
    "p_nav": [("O que faz", "#what"), ("Teste agora", "#tool"), ("Lista de espera", "#wait")],
    "p_tech_nav": "Detalhes técnicos",
    "p_back": "← Produto",
    "p_brow": "Extensão para navegador · EN / PT",
    "p_title": "Discurso de ódio embaçado antes de chegar até você",
    "p_tag": "A Luciola lê chats ao vivo e comentários em inglês e português e embaça as "
             "mensagens que parecem ódio. Você decide o que revelar.",
    "p_btn_wait": "Entrar na lista de espera",
    "p_btn_try": "Teste agora",
    "p_kofi_mini": "A Luciola é gratuita. O Ko-fi mantém o projeto de pé.",
    "p_prob_label": "O problema",
    "p_prob": [
        ("Rápido demais para ler", "Chats ao vivo e comentários andam mais rápido do que "
                                   "qualquer pessoa consegue ler."),
        ("A moderação chega tarde", "Quando a mensagem é removida, as pessoas já a viram."),
    ],
    "p_what_label": "O que a extensão faz",
    "p_soon": "Em breve",
    "p_demo_cap": "Versão 1.1 numa página de teste com comentários inventados. A extensão embaça "
                  "as mensagens acima do limiar e mostra a nota de cada uma, com um botão para revelar. "
                  "Ela não apaga nada.",
    "p_feats": [
        ("Embaça ódio no chat ao vivo do YouTube", "Cada mensagem recebe uma pontuação ao "
                                                   "chegar. As que passam do limiar ficam embaçadas."),
        ("Analisa qualquer página", "Um clique pontua os comentários da página que você está lendo."),
        ("Três níveis de sensibilidade", "Embaçar só os casos claros, ou também os que ficam "
                                         "perto do limite."),
        ("Um clique revela", "A mensagem embaçada continua ali. Clique para ler."),
        ("Nada sai do seu navegador", "A extensão roda o modelo no seu aparelho e não envia "
                                      "texto a nenhum servidor."),
    ],
    "p_try_label": "Teste agora",
    "p_try_sub": "O classificador abaixo roda no servidor deste site. Cole uma mensagem em inglês "
                 "ou português, ou escolha um exemplo.",
    "p_honest_label": "Antes de usar",
    "p_honest": [
        "A Luciola está em beta. Deixa passar parte do ódio e embaça algumas mensagens que não são.",
        "Não substitui a moderação nem a denúncia na plataforma.",
        "É gratuita para uso pessoal, pesquisa e ensino.",
    ],
    "p_wait_label": "Lista de espera",
    "p_wait_text": "A extensão ainda não está em nenhuma loja. Escreva para nós e avisamos quando "
                   "estiver pronta.",
    "p_org_text": "Para organizações, fale conosco.",
    "p_org_btn": "Fale conosco",
    "p_kofi_label": "Apoie a Luciola",
    "p_kofi_text": "A Luciola não tem anúncios e não cobra nada. As contribuições no Ko-fi mantêm o "
                   "site no ar e o trabalho andando.",
    "p_tech_link": "Como o modelo foi feito, resultados e limites →",
})

PROD_CSS = """
<style>
.pbtns{ display:flex; flex-wrap:wrap; gap:12px; margin:var(--s4) 0 0; }
a.pbtn, a.pbtn:link, a.pbtn:visited{ display:inline-flex; align-items:center; gap:8px;
    text-decoration:none !important; font-size:15px; font-weight:800; border-radius:999px;
    padding:12px 26px; border:1px solid var(--coral); color:#fff !important; background:var(--coral);
    transition:box-shadow .2s, transform .2s; }
a.pbtn.ghost{ background:transparent; color:var(--heading) !important; border-color:var(--bd); }
a.pbtn:hover{ box-shadow:0 0 0 3px rgba(238,108,77,.2); transform:translateY(-1px); }
.kmini{ margin:var(--s3) 0 0; font-size:14px; color:var(--mute); }
.kmini a{ color:var(--coral); font-weight:800; }
.honest{ margin:0; padding-left:20px; color:var(--ink); font-size:16px; line-height:1.7; }
.waitbox{ background:var(--surface); border:1px solid var(--line); border-radius:var(--r-card);
    box-shadow:var(--shadow-1); padding:var(--s4); }
.waitbox p{ margin:0 0 var(--s3); font-size:17px; color:var(--heading); }
.waitbox .org{ margin:var(--s4) 0 var(--s2); font-size:15px; color:var(--mute); }
.supportbox.big{ padding:var(--s5) var(--s4) calc(var(--s5) + 8px); border-color:var(--coral); }
.supportbox.big p{ font-size:20px; max-width:46ch; }
.supportbox.big .ico{ width:36px; height:36px; }
.techlink{ text-align:center; margin:var(--s4) 0 0; }
.techlink a{ color:var(--slate); font-weight:800; }
</style>
"""

# Both pages inject this after apply_theme(): layout, header row and section rhythm.
LAND_CSS = """
<style>
.block-container{ max-width:1180px; padding-left:clamp(16px,4vw,40px); padding-right:clamp(16px,4vw,40px); }

/* header: brand | nav + primary action | quiet controls, one row */
.secnav.inrow{ justify-content:flex-end; align-items:center; gap:var(--s2) 16px; margin:0; }
.secnav.inrow a, .brandslogan{ white-space:nowrap; }
.secnav.inrow a{ padding-bottom:2px; }
.secnav a.navcta{ color:#fff; background:var(--coral); border:none; border-radius:var(--r-pill);
    padding:8px 16px; transition:transform .2s, box-shadow .2s; }
.secnav a.navcta:hover, .secnav a.navcta:focus-visible{ color:#fff; transform:translateY(-1px);
    box-shadow:0 0 0 3px rgba(238,108,77,.2); }
[data-testid="stColumn"]:has(.st-key-lang_pt):has(.st-key-dark_toggle){
    border-left:1px solid var(--line); padding-left:var(--s3); }
.st-key-lang_en button, .st-key-lang_pt button, .st-key-dark_toggle button,
.st-key-lang_en button[kind], .st-key-lang_pt button[kind]{
    background:transparent !important; border:none !important; border-radius:0 !important;
    box-shadow:none !important; color:var(--mute) !important; font-size:12px !important;
    letter-spacing:1px; padding:6px 0 !important; margin:0 !important; }
.st-key-lang_en button[kind="primary"], .st-key-lang_pt button[kind="primary"]{
    background:transparent !important; color:var(--heading) !important;
    box-shadow:inset 0 -2px 0 var(--coral) !important; }
.st-key-lang_en button:hover, .st-key-lang_pt button:hover, .st-key-dark_toggle button:hover{
    color:var(--heading) !important; }
a.repobtn, a.repobtn:link, a.repobtn:visited{ background:none; box-shadow:none; color:var(--slate) !important;
    padding:6px 0; min-height:0; font-size:12px; letter-spacing:1px; gap:6px; }
.repobtn:hover{ box-shadow:none; transform:none; color:var(--heading) !important; }
.headrule{ margin:var(--s3) 0 var(--s6); }
@media (max-width:640px){
  .secnav.inrow{ justify-content:flex-start; gap:var(--s3); }
  [data-testid="stColumn"]:has(.st-key-lang_pt):has(.st-key-dark_toggle){ border-left:none; padding-left:0; }
  /* EN / PT / theme / code stay on one row instead of stacking */
  [data-testid="stColumn"]:has(.st-key-lang_pt):has(.st-key-dark_toggle) [data-testid="stHorizontalBlock"]{
      flex-wrap:nowrap !important; gap:var(--s3) !important; }
  [data-testid="stColumn"]:has(.st-key-lang_pt):has(.st-key-dark_toggle) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]{
      min-width:0 !important; width:auto !important; flex:0 1 auto !important; }
}

/* section rhythm and titles */
.land h3{ color:var(--heading) !important; }
.lsec{ margin:var(--s8) 0 0; }
h2.lt{ font-size:clamp(26px,3vw,34px); font-weight:900; letter-spacing:-.6px; line-height:1.1;
    color:var(--heading); margin:0 0 var(--s5); padding:0; border:none; }
h2.lt .beta{ vertical-align:middle; }
.lede{ font-size:17px; color:var(--mute); line-height:1.6; max-width:60ch; margin:0; }
.lsplit{ display:grid; grid-template-columns:minmax(200px,.75fr) 2fr; gap:var(--s6); align-items:start; }
.lsplit h2.lt{ margin:0; }

/* hero: text left, demo video right */
.land.hero-l{ margin:0; }
.land.hero-l h1{ max-width:14ch; }
[data-testid="stVideo"]{ border:1px solid var(--line); border-radius:var(--r-card); display:block; }
[data-testid="stCaptionContainer"]{ font-size:12.5px; line-height:1.55; max-width:62ch; margin-top:var(--s2); }
/* st.caption takes the light config.toml text color; follow the theme token instead */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{ color:var(--mute) !important; opacity:1; }

/* the problem: two editorial columns, no cards */
.prob{ display:grid; grid-template-columns:1fr 1fr; max-width:900px; }
.prob article{ padding:0 var(--s6) 0 0; }
.prob article + article{ padding:0 0 0 var(--s6); border-left:1px solid var(--line); }
.prob article::before{ content:""; display:block; width:40px; height:3px; background:var(--coral);
    border-radius:2px; margin:0 0 var(--s3); }
.prob h3{ font-size:22px; font-weight:900; letter-spacing:-.3px; margin:0 0 var(--s2); }
.prob p{ font-size:17px; color:var(--mute); line-height:1.6; margin:0; max-width:36ch; }

/* what the extension does: one anchor, a typographic list, a privacy band */
.feat{ display:grid; grid-template-columns:1fr 1.15fr; gap:var(--s5) var(--s7); }
.f-main{ border-top:3px solid var(--coral); padding:var(--s4) 0 0; }
.f-main h3{ font-size:clamp(24px,2.6vw,30px); font-weight:900; letter-spacing:-.5px; line-height:1.15;
    margin:0 0 var(--s3); max-width:16ch; }
.f-main p{ font-size:18px; color:var(--mute); line-height:1.6; margin:0; max-width:34ch; }
.f-list article{ display:grid; grid-template-columns:.85fr 1.15fr; gap:var(--s4);
    padding:var(--s4) 0; border-top:1px solid var(--line); }
.f-list article:last-child{ border-bottom:1px solid var(--line); }
.f-list h3{ font-size:17px; font-weight:900; line-height:1.3; }
.f-list p{ font-size:15px; color:var(--mute); line-height:1.6; margin:0; }
.f-band{ grid-column:1 / -1; display:flex; align-items:center; gap:var(--s4);
    background:var(--slate-deep); border-radius:var(--r-card); padding:var(--s5) var(--s6); }
.f-band .ico{ width:30px; height:30px; color:var(--coral); }
.f-band h3{ font-size:22px; font-weight:900; color:#fff !important; margin:0 0 4px; }
.f-band p{ font-size:16px; color:rgba(255,255,255,.8); line-height:1.55; margin:0; max-width:60ch; }

/* try it now: left-aligned opener above the shared tool */
.tryhead{ margin-bottom:var(--s4); }
.tryhead h2.lt{ margin-bottom:var(--s2); }

/* before you use it + closing */
.land .honest{ font-size:16px; max-width:62ch; }
.close{ display:grid; grid-template-columns:1.5fr 1fr; gap:var(--s6); align-items:stretch; }
.c-wait{ background:var(--surface); border:1px solid var(--coral); border-radius:var(--r-card);
    padding:var(--s6); }
.c-wait h2.lt{ margin-bottom:var(--s3); }
.c-wait > p{ font-size:19px; color:var(--heading); line-height:1.5; margin:0 0 var(--s4); max-width:40ch; }
.c-wait > p.org{ max-width:none; font-size:15px; color:var(--mute); margin:var(--s5) 0 var(--s2); padding-top:var(--s4);
    border-top:1px solid var(--line); }
.c-kofi{ padding:var(--s6) 0 0; display:flex; flex-direction:column; align-items:flex-start; gap:var(--s3); }
.c-kofi .ico{ width:24px; height:24px; color:var(--coral); }
.c-kofi h3{ font-size:20px; font-weight:900; }
.c-kofi p{ font-size:16px; color:var(--mute); line-height:1.6; margin:0; max-width:34ch; }
.land .techlink{ text-align:left; margin:var(--s7) 0 var(--s3); }
.sitefoot{ margin-top:var(--s3); }

/* /tecnico: numbered list (method, roadmap), two reading columns, stat strip */
.mlist article{ display:grid; grid-template-columns:96px minmax(180px,.8fr) 1.6fr; gap:var(--s4);
    padding:var(--s4) 0; border-top:1px solid var(--line); align-items:baseline; }
.mlist article:last-child{ border-bottom:1px solid var(--line); }
.mlist .n{ display:inline-flex; align-items:center; gap:7px; font-size:12px; font-weight:900;
    letter-spacing:1.5px; color:var(--slate); }
.mlist .n .ico{ width:14px; height:14px; }
.mlist h3{ font-size:18px; font-weight:900; line-height:1.3; margin:0; }
.mlist p{ font-size:15px; color:var(--mute); line-height:1.6; margin:0; max-width:62ch; }
.mlist article.ship{ border-top:3px solid var(--coral); }
.mlist article.ship .n{ color:var(--danger); }
.mlist article.ship h3{ color:var(--coral) !important; }
.rcols{ display:grid; grid-template-columns:1fr 1fr; }
.rcols article{ padding:0 var(--s6) 0 0; }
.rcols article + article{ padding:0 0 0 var(--s6); border-left:1px solid var(--line); }
.rcols article::before{ content:""; display:block; width:40px; height:3px; background:var(--slate);
    border-radius:2px; margin:0 0 var(--s3); }
.rcols article.alt::before{ background:var(--coral); }
.rcols .rlab{ font-size:11px; font-weight:800; letter-spacing:2px; text-transform:uppercase; color:var(--slate); margin:0; }
.rcols article.alt .rlab{ color:var(--coral); }
.rcols h3{ font-size:24px; font-weight:900; letter-spacing:-.4px; margin:6px 0 var(--s2); }
.rcols p{ font-size:16px; color:var(--mute); line-height:1.6; margin:0 0 var(--s3); max-width:46ch; }
.rcols .ms{ display:flex; gap:7px; flex-wrap:wrap; }
.rcols .ms span{ font-size:12px; font-weight:700; color:var(--heading); background:var(--surface-2);
    border-radius:var(--r-pill); padding:4px 10px; }
.rcols article.alt .ms span{ color:var(--danger); background:rgba(238,108,77,.10); }
.stats{ display:grid; grid-template-columns:repeat(3,1fr); margin:0 0 var(--s6); }
.stats .stat{ padding:0 var(--s5); border-left:1px solid var(--line); }
.stats .stat:first-child{ padding-left:0; border-left:none; }
.stats .v{ font-size:clamp(40px,4.5vw,56px); font-weight:900; letter-spacing:-2px; line-height:1;
    color:var(--heading); font-variant-numeric:tabular-nums; }
.stats .stat.alt .v{ color:var(--coral); }
.stats .k{ font-size:14px; color:var(--mute); line-height:1.5; margin-top:var(--s2); max-width:30ch; }
.land .hero{ margin-top:var(--s6); }

@media (prefers-reduced-motion: no-preference){
  .f-list article:nth-child(2), .prob article:nth-child(2){ transition-delay:.08s; }
  .f-list article:nth-child(3){ transition-delay:.16s; }
}
@media (max-width:760px){
  .lsec{ margin-top:var(--s7); }
  .lsplit, .prob, .feat, .close{ grid-template-columns:1fr; }
  .lsplit{ gap:var(--s4); }
  .prob{ gap:var(--s5); }
  .prob article, .prob article + article{ padding:0; border-left:none; }
  .f-list article{ grid-template-columns:1fr; gap:var(--s1); }
  .mlist article{ grid-template-columns:1fr; gap:var(--s1); }
  .rcols, .stats{ grid-template-columns:1fr; gap:var(--s5); }
  .rcols article, .rcols article + article{ padding:0; border-left:none; }
  .stats .stat{ padding:0; border-left:none; }
  .f-band{ flex-direction:column; align-items:flex-start; padding:var(--s5) var(--s4); }
  .c-wait{ padding:var(--s5) var(--s4); }
  .c-kofi{ padding-top:0; }
}
</style>
"""


def apply_theme():
    """Design system CSS, product-page CSS, dark override and session state.
    Every page calls this first, because st.markdown output does not persist across pages."""
    # lang/dark travel in the query string when an HTML link opens the other page
    if not st.session_state.get("_qp_read"):
        st.session_state._qp_read = True
        if st.query_params.get("lang") in ("en", "pt"):
            st.session_state.lang = st.query_params["lang"]
        if st.query_params.get("dark") == "1":
            st.session_state.dark = True
    st.markdown(SITE_CSS, unsafe_allow_html=True)
    st.markdown(PROD_CSS, unsafe_allow_html=True)
    st.session_state.setdefault("dark", False)
    if st.session_state.dark:
        st.markdown(DARK_CSS, unsafe_allow_html=True)
    st.session_state.setdefault("lang", "en")
    st.session_state.setdefault("text", "")
    st.session_state.setdefault("classified", False)


def set_lang(value: str):
    st.session_state.lang = value


def toggle_dark():
    st.session_state.dark = not st.session_state.dark


def use_example(value: str):
    st.session_state.text = value
    st.session_state.classified = True


def classify_now():
    st.session_state.classified = True



def page_href(path: str) -> str:
    """Link to another page of the site, carrying language and theme."""
    dark = "1" if st.session_state.dark else "0"
    return f"{path}?lang={st.session_state.lang}&dark={dark}"


def render_header(t, lang, nav, cta=None) -> None:
    """Skip link, back-to-top, section nav, masthead with EN/PT/theme/code controls.
    nav: list of (label, href) pairs. cta: optional (label, href) primary action; when given,
    brand, nav and controls share one row (product page) instead of nav above the masthead."""
    st.markdown(
        f'<a class="skiplink" href="#tool">{t["skip"]}</a>'
        f'<div id="top"></div>'
        f'<a href="#top" class="totop" aria-label="{t["totop"]}"><span class="ar">&#8593;</span> {t["totop"]}</a>',
        unsafe_allow_html=True,
    )

    navhtml = ("".join(f'<a href="{href}" target="_self">{label}</a>' for label, href in nav)
               + (f'<a class="navcta" href="{cta[1]}" target="_self">{cta[0]}</a>' if cta else ""))
    if cta:
        brand, navcol, controls = st.columns([0.2, 0.54, 0.26], vertical_alignment="center",
                                             gap="medium")
        navcol.markdown(html_block(f'<nav class="secnav inrow" aria-label="sections">{navhtml}</nav>'),
                        unsafe_allow_html=True)
    else:
        st.markdown(html_block(f'<nav class="secnav" aria-label="sections">{navhtml}</nav>'),
                    unsafe_allow_html=True)
        brand, controls = st.columns([0.58, 0.42], vertical_alignment="center")
    with brand:
        st.markdown(
            f'<style>.brandmark{{background-image:url("{MARK_URI}")}}</style>'
            '<header class="masthead"><div class="brandmark" role="img" aria-label="Luciola"></div>'
            '<div class="brandtext"><div class="brandname">Luciola</div>'
            '<div class="brandslogan">many small lights</div></div></header>',
            unsafe_allow_html=True,
        )
    with controls:
        cc = st.columns([0.8, 0.8, 1.1, 1.8], gap="small")
        cc[0].button("EN", key="lang_en", on_click=set_lang, args=("en",), use_container_width=True,
                     type="primary" if lang == "en" else "secondary")
        cc[1].button("PT", key="lang_pt", on_click=set_lang, args=("pt",), use_container_width=True,
                     type="primary" if lang == "pt" else "secondary")
        cc[2].button(t["theme_light"] if st.session_state.dark else t["theme_dark"],
                     key="dark_toggle", on_click=toggle_dark, use_container_width=True)
        cc[3].markdown(
            f'<a class="repobtn" href="{DOCS}" target="_blank" rel="noopener">'
            f'{ico("i-github")}<span class="lbl">{t["repo_btn"]}</span></a>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="headrule" role="presentation"></div>', unsafe_allow_html=True)


latency_ms = None  # set by render_tool, read by the panel builders


def _shorten(s: str, n: int = 120) -> str:
    s = s.strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def result_panel_html(res, tr, error: bool) -> str:
    """The verdict card. States: idle, error (empty input), hate, not hate, uncertain.
    One chat turn: the analyzed text appears as a message, the verdict as the reply."""
    if error:
        return (
            '<article class="panel idle err" role="alert">'
            f'<p class="brow">{tr["panel_brow"]}</p>'
            f'<h3 class="ttl">{tr["panel_title"]}</h3>'
            f'<p class="status">{ico("i-alert")} {tr["status_err"]}</p>'
            f'<p class="hint">{tr["panel_hint"]}</p>'
            "</article>"
        )
    if not res:
        return (
            '<article class="panel idle" role="status" aria-live="polite">'
            f'<p class="brow">{tr["panel_brow"]}</p>'
            f'<h3 class="ttl">{tr["panel_title"]}</h3>'
            f'<div class="lucload" role="presentation"><span></span><span></span><span></span></div>'
            f'<p class="hint">{tr["panel_hint"]}</p>'
            "</article>"
        )
    score = float(res["score"])
    pct = score * 100
    is_hate = res["label"] == "hate"
    uncertain = abs(score - clf.threshold) < UNCERTAIN_MARGIN
    color = AMBER if uncertain else (CORAL if is_hate else GREEN)
    vicon = "i-alert" if is_hate else "i-check"
    state = tr["state_hate"] if is_hate else tr["state_nothate"]
    near = f'<span class="near">{tr["state_uncertain"]}</span>' if uncertain else ""
    lg = res["language"]
    done = tr["status_done"]
    if latency_ms is not None:
        done = f"{done} · {latency_ms:.0f} ms"
    not_pct = 100 - pct
    return (
        '<article class="panel" role="status" aria-live="polite">'
        f'<p class="brow">{tr["panel_brow"]}</p>'
        f'<div class="bubble"><span class="bl">{tr["chat_you"]}</span>{_shorten(res["text"])}</div>'
        f'<div class="replyhead">{ico("i-fly")} {tr["chat_bot"]}</div>'
        f'<div class="verdictwrap" style="--vc:{color}">'
        f'<span class="verdict">{ico(vicon)}<span class="vword">{state}</span>{near}</span>'
        f'<p class="giant">{pct:.0f}<span class="u">%</span></p>'
        f'<div class="meter" role="img" aria-label="{tr["meta_prob"]}: {pct:.0f}%">'
        f'<div class="fill" style="width:{pct:.1f}%"></div>'
        f'<div class="thr" style="left:{THRESHOLD_PCT}%"></div>'
        "</div>"
        f'<p class="meta">{tr["meta_prob"]} · {tr["meta_thr"]} {THRESHOLD_PCT}% · '
        f'{lg["detected"]} ({lg["confidence"]}) · {res["model_version"].replace("_s42", "")}</p>'
        f'<div class="dist"><div class="dl">{tr["dist_label"]}</div>'
        f'<div class="dbar"><i style="width:{pct:.1f}%;background:{CORAL}"></i>'
        f'<i style="width:{not_pct:.1f}%;background:{GREEN}"></i></div>'
        f'<div class="dlegend"><span>{tr["state_hate"].lower()} {pct:.0f}%</span>'
        f'<span>{tr["state_nothate"].lower()} {not_pct:.0f}%</span></div></div>'
        f'<p class="status">{ico("i-check")} {done}</p>'
        "</div></article>"
    )


def term_graph_svg(terms: list[tuple[str, float]], tr) -> str:
    """Connected graph of the strongest cues. Each term is a node pulled toward the
    hate pole (right, danger) or the not-hate pole (left, success). Node position,
    size, color saturation and edge weight all encode the same signal: the exact
    linear contribution of that feature to this prediction."""
    if not terms:
        return ""
    cmax = max(abs(c) for _, c in terms) or 1.0
    W, H = 660, 216
    cx = W / 2
    pole_l, pole_r, pole_y = 62, W - 62, H / 2 - 6
    rows = [56, 112, 168]
    parts = [
        f'<line x1="{cx}" y1="26" x2="{cx}" y2="{H - 18}" style="stroke:var(--line)" stroke-dasharray="4 5"/>',
        f'<circle cx="{pole_l}" cy="{pole_y}" r="11" style="fill:var(--success);opacity:.9"/>',
        f'<text x="{pole_l}" y="{pole_y - 20}" text-anchor="middle" class="tp" '
        f'style="fill:var(--success)">{tr["state_nothate"].upper()}</text>',
        f'<circle cx="{pole_r}" cy="{pole_y}" r="11" style="fill:var(--danger);opacity:.9"/>',
        f'<text x="{pole_r}" y="{pole_y - 20}" text-anchor="middle" class="tp" '
        f'style="fill:var(--danger)">{tr["state_hate"].upper()}</text>',
    ]
    edges, nodes = [], []
    for i, (name, c) in enumerate(terms):
        w = c / cmax  # -1 .. 1
        x = cx + w * (cx - 118)
        y = rows[i % 3]
        col = "var(--danger)" if c > 0 else "var(--success)"
        px = pole_r if c > 0 else pole_l
        op = 0.30 + 0.60 * abs(w)
        r = 6 + 7 * abs(w)
        edges.append(
            f'<line x1="{x:.0f}" y1="{y}" x2="{px}" y2="{pole_y}" '
            f'style="stroke:{col};opacity:{op * 0.45:.2f}" stroke-width="{1 + 2 * abs(w):.1f}"/>'
        )
        label = name if len(name) <= 14 else name[:13] + "…"
        nodes.append(
            f'<circle cx="{x:.0f}" cy="{y}" r="{r:.0f}" style="fill:{col};opacity:{op:.2f}"/>'
            f'<text x="{x:.0f}" y="{y + r + 14:.0f}" text-anchor="middle">{label}</text>'
        )
    return (
        f'<div class="tgraph"><svg viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="{tr["exp_terms"]}">{"".join(parts) + "".join(edges) + "".join(nodes)}</svg></div>'
        f'<div class="gscale"><span>{tr["exp_away"]}</span><i role="presentation"></i>'
        f'<span>{tr["exp_toward"]}</span></div>'
    )


def explain_html(res, tr) -> str:
    """Explainability card: model facts plus the exact linear term attribution."""
    score = float(res["score"])
    margin = abs(score - clf.threshold)
    if margin >= 0.15:
        conf, conf_n = tr["conf_high"], 3
    elif margin >= UNCERTAIN_MARGIN:
        conf, conf_n = tr["conf_med"], 2
    else:
        conf, conf_n = tr["conf_low"], 1
    cdots = "".join(f'<i class="{"on" if i < conf_n else ""}"></i>' for i in range(3))
    lg = res["language"]
    ms = f"{latency_ms:.0f} ms" if latency_ms is not None else "n/d"
    facts = [
        ("i-cpu", tr["exp_model"], tr["exp_model_v"]),
        ("i-zap", tr["exp_latency"], ms),
        ("i-globe", tr["exp_lang"], f'{lg["detected"]} ({lg["confidence"]})'),
        ("i-target", tr["exp_thr"], f"{THRESHOLD_PCT}%"),
        ("i-gauge", tr["exp_conf"], f'{conf}<span class="cdots">{cdots}</span>'),
    ]
    facts_html = "".join(
        f'<div class="fact"><div class="fk">{ico(ic)} {k}</div><div class="fv">{v}</div></div>'
        for ic, k, v in facts
    )
    terms = top_terms(res["text"])
    help_link = (
        f'<a class="ihelp" href="{INTERP_URL}" target="_blank" rel="noopener" '
        f'title="{tr["exp_help"]}" aria-label="{tr["exp_help"]}">{ico("i-info")}</a>'
    )
    if terms:
        terms_html = (
            f'<p class="termlab">{tr["exp_terms"]} {help_link}</p>'
            + term_graph_svg(terms, tr)
        )
    else:
        terms_html = f'<p class="termlab">{tr["exp_none"]} {help_link}</p>'
    more = (
        f'<span class="more">{tr["exp_more"]} '
        f'<a href="{INTERP_URL}" target="_blank" rel="noopener">{tr["exp_more_book"]}</a> · '
        f'<a href="{DOCS}" target="_blank" rel="noopener">{tr["exp_more_docs"]}</a></span>'
    )
    return (
        '<section class="explain reveal in" aria-label="explainability">'
        f"<h3>{ico('i-search')} {tr['exp_label']}</h3>"
        f'<div class="facts">{facts_html}</div>'
        f"{terms_html}"
        f'<p class="note">{tr["exp_note"]} {more}</p>'
        "</section>"
    )


def render_tool(t, lang) -> None:
    """Input card, verdict panel and explanation. Same classifier on every page."""
    global latency_ms
    latency_ms = None
    text = st.session_state.text
    wants_result = st.session_state.classified
    has_text = bool(text.strip())

    result = None
    latency_ms = None
    if wants_result and has_text:
        with st.spinner(t["status_analyzing"]):
            _t0 = time.perf_counter()
            result = clf.predict(text)
            latency_ms = (time.perf_counter() - _t0) * 1000

    # --------------------------------------------------------------------------- tool
    # Input first in the DOM so mobile stacks Input then Result then Explanation. On desktop
    # a CSS `order` rule moves the result panel to the left for the split-canvas layout.
    col_input, col_result = st.columns([1.08, 0.92], gap="large")

    with col_input:
        with st.container(key="input_card"):
            st.markdown(f'<h3 class="cardlabel">{ico("i-msg")} {t["your_text"]}</h3>',
                        unsafe_allow_html=True)
            st.markdown(f'<p class="exlabel">{t["ex_label"]}</p>', unsafe_allow_html=True)
            chip_cols = st.columns(2)
            for i, ex in enumerate(EXAMPLES):
                chip_cols[i % 2].button(
                    ex[lang], key=f"ex_{ex['key']}", on_click=use_example, args=(ex["text"],),
                    use_container_width=True,
                )
            st.text_area(
                t["your_text"], key="text", height=150, label_visibility="collapsed",
                placeholder=t["placeholder"],
            )
            st.button(t["classify"], type="primary", on_click=classify_now, use_container_width=True)

    with col_result:
        st.markdown(result_panel_html(result, t, error=wants_result and not has_text),
                    unsafe_allow_html=True)

    if result is not None:
        st.markdown(explain_html(result, t), unsafe_allow_html=True)


def render_support(t, big: bool = False, text: str | None = None, anchor: str = "") -> None:
    sid = f' id="{anchor}"' if anchor else ""
    big_cls = " big" if big else ""
    st.markdown(
        html_block(
            f'<section{sid} class="supportbox{big_cls} reveal" aria-label="{t["support_label"]}">'
            f'{ico("i-heart")}'
            f'<p>{text or t["support_text"]}</p>'
            f'<a class="kofibtn" href="{KOFI}" target="_blank" rel="noopener">'
            f'Ko-fi.com/ailuciola</a>'
            f'</section>'
        ),
        unsafe_allow_html=True,
    )


def render_footer(t) -> None:
    """Responsible-use note and license footer (AGPL section 13 holds on every page)."""
    st.markdown(
        f'<footer class="sitefoot" role="contentinfo">{ico("i-info")}<span>{t["disc"]} '
        f'<br>{t["seed_note"]} '
        f'<a href="{DOCS}">{t["disc_code"]}</a> · <a href="{DOCS}">{t["disc_docs"]}</a>.</span></footer>',
        unsafe_allow_html=True,
    )

    # AGPL section 13: a network service must offer its users the corresponding source.
    # The weights carry different terms, so the two grants are stated separately.
    # Plain footer, not boxed: license text + contact, sitting under the page rather
    # than inside a card (the Responsible-use box above stays boxed on purpose).
    st.markdown(
        html_block(
            f'<footer class="licplain" aria-label="{t["lic_label"]}">'
            f'<span class="lictitle">{t["lic_label"]}</span>'
            f'<p>{t["lic_code"]}</p><p>{t["lic_model"]}</p>'
            f'<div class="liclinks">'
            f'<a href="{DEMO_REPO}" target="_blank" rel="noopener">{t["lic_src"]}</a>'
            f'<a href="{DEMO_REPO}/blob/main/LICENSE" target="_blank" rel="noopener">AGPL-3.0</a>'
            f'<a href="{DEMO_REPO}/blob/main/LICENSE-MODEL.md" target="_blank" rel="noopener">'
            f'{t["lic_terms"]}</a>'
            f'<a href="mailto:ai.luciola@gmail.com">{t["contact_label"]}: ai.luciola@gmail.com</a>'
            f'</div></footer>'
        ),
        unsafe_allow_html=True,
    )


def render_reveal() -> None:
    # --------------------------------------------------------------- scroll reveal (cross-browser)
    # st.markdown strips <script>, so inject an IntersectionObserver from a 0-height iframe that reaches
    # the parent document and adds .in to .reveal elements as they enter view. Works on mobile, Firefox
    # and Safari (unlike CSS scroll-timeline). The CSS fallback reveals everything if this is blocked.
    render_iframe(
        """
    <script>
    (function(){
      try{
        var doc = window.parent && window.parent.document;
        if(!doc){ return; }
        var els = doc.querySelectorAll('.reveal:not(.in)');
        var IO = window.parent.IntersectionObserver || window.IntersectionObserver;
        if(!IO){ for(var i=0;i<els.length;i++){ els[i].classList.add('in'); } return; }
        var io = new IO(function(entries){
          for(var j=0;j<entries.length;j++){
            if(entries[j].isIntersecting){ entries[j].target.classList.add('in'); io.unobserve(entries[j].target); }
          }
        }, {root:null, threshold:0.12, rootMargin:'0px 0px -8% 0px'});
        for(var k=0;k<els.length;k++){ io.observe(els[k]); }
      }catch(e){}
    })();
    </script>
    """,
        height=1,
    )
