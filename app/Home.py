"""Streamlit interface for the Zellige Colab inference API."""

import base64
from io import BytesIO

import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Zellige AI Studio", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root { --navy:#102645; --gold:#d4a040; --line:#dce4f1; }
html, body, [class*="st-"] { font-family:'DM Sans',Arial,sans-serif; }
.stApp { background:#f6f8fd; color:var(--navy); }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1500px; padding:2rem 2.1rem 1.5rem; }
.block-container::before { content:""; position:absolute; z-index:0; top:0; right:0; width:47%; height:280px; pointer-events:none; opacity:.75; background:radial-gradient(circle at 80% 20%,#c3d5f2 0,transparent 55%), repeating-conic-gradient(from 0deg at 82% 50%,transparent 0deg 17deg,#d8e3f6 18deg 20deg,transparent 21deg 45deg); mask-image:linear-gradient(to left,black,transparent); }
.block-container > div { position:relative; z-index:1; }
[data-testid="stSidebar"] { background:linear-gradient(165deg,#091b34 0%,#102f59 100%); border-right:0; width:220px!important; min-width:220px!important; max-width:220px!important; }
[data-testid="stSidebarCollapseButton"] { display:none!important; }
[data-testid="stSidebar"] > div:first-child { padding:1.4rem .55rem; }
[data-testid="stSidebar"] * { color:#f5f7ff; }
[data-testid="stSidebar"] .stButton button { width:100%; text-align:left; justify-content:flex-start; white-space:nowrap; border:0; border-radius:10px; background:transparent; color:#e7edf8; font-weight:700; font-size:.91rem; min-height:2.75rem; padding:.55rem .8rem; }
[data-testid="stSidebar"] .stButton button:hover { background:#264369; color:white; }
.brand { text-align:center; margin:0 auto 2rem; }
.brand-mark { color:#e4af4c; font-size:3.1rem; line-height:1; }
.brand-name { font-size:1.35rem; letter-spacing:.04em; font-weight:800; margin-top:.55rem; }
.brand-sub { color:#dfad55!important; font-size:.7rem; letter-spacing:.15em; font-weight:700; }
.sidebar-rule { border-top:1px solid #7790b0; opacity:.65; margin:1.35rem .7rem; }
.sidebar-powered { color:#b5c5dc!important; font-size:.78rem; line-height:1.7; margin:.4rem .75rem; }
.sidebar-powered b { color:white; }
.sidebar-ornament { margin-top:7rem; text-align:center; color:#b98d48!important; font-size:6rem; opacity:.32; line-height:1; }
.page-title { font-size:2.25rem; line-height:1.14; letter-spacing:-.045em; font-weight:800; color:#0d2443; margin:.35rem 0 .45rem; }
.page-title span { color:#d8a03e; }
.page-subtitle { color:#365071; font-size:.93rem; margin-bottom:1.2rem; }
div[data-testid="stHorizontalBlock"] { gap:.6rem; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border:1px solid #e9edf5!important; border-radius:15px!important; box-shadow:0 10px 30px #173a7011; }
div[data-testid="stVerticalBlockBorderWrapper"] > div { padding:.78rem .95rem .85rem; }
.section-heading { color:#102747; font-size:1rem; font-weight:800; margin:.1rem 0 .65rem; }
.section-heading .number { display:inline-flex; align-items:center; justify-content:center; background:#102747; color:white; border-radius:50%; width:1.7rem; height:1.7rem; margin-right:.55rem; font-size:.75rem; }
.section-heading .check { display:inline-flex; align-items:center; justify-content:center; background:#15966d; color:white; border-radius:50%; width:1.35rem; height:1.35rem; margin-right:.6rem; font-size:.78rem; }
[data-testid="stWidgetLabel"] p { color:#203a60; font-weight:800; font-size:.81rem; }
div[data-testid="stTextArea"] textarea { background:#fbfcff; border:1px solid #dbe3f1; border-radius:10px; color:#143054; font-size:.86rem; line-height:1.5; }
div[data-testid="stTextArea"] textarea:focus { border-color:#c99331; box-shadow:0 0 0 2px #d2a24422; }
div[data-testid="stSelectbox"] > div > div, div[data-testid="stNumberInput"] > div > div { background:#fbfcff; border-color:#dbe3f1; border-radius:9px; }
div[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] { background:#c18a2c; border-color:#c18a2c; }
div.stButton > button[kind="primary"] { background:linear-gradient(110deg,#e9b95c,#a87320); border:0; border-radius:10px; color:white; font-weight:800; min-height:2.8rem; box-shadow:0 4px 12px #bc8a3938; }
div.stButton > button[kind="primary"]:hover { background:linear-gradient(110deg,#f0c46c,#b47c23); color:white; }
[data-testid="stAlert"] { border-radius:9px; }
[data-testid="stImage"] img { border-radius:11px; }
.result-meta { color:#3c5475; font-size:.76rem; margin:.45rem 0 .7rem; }
.empty-result { min-height:320px; display:flex; align-items:center; justify-content:center; flex-direction:column; text-align:center; color:#637b9d; background:#f8faff; border:1px dashed #dbe4f3; border-radius:12px; }
.empty-result .star { color:#d1a14b; font-size:2.6rem; }
.empty-result strong { color:#173454; font-size:1rem; }
.home-hero { background:linear-gradient(120deg,#102a4c,#1e4975); border-radius:17px; padding:2rem 2.2rem; color:white; margin:.15rem 0 1.2rem; box-shadow:0 10px 25px #1a3b6633; }
.home-hero h2 { color:white; font-size:1.8rem; margin:0 0 .55rem; }
.home-hero p { color:#dfebfb; max-width:660px; margin:0; line-height:1.7; }
.home-card { min-height:175px; background:white; border:1px solid #e3e9f4; border-radius:14px; padding:1.2rem 1.25rem; box-shadow:0 8px 24px #173a700e; }
.home-card .symbol { font-size:1.9rem; color:#be8b34; line-height:1; }
.home-card h3 { font-size:1.05rem; color:#102747; margin:.7rem 0 .4rem; }
.home-card p { color:#526a88; font-size:.88rem; line-height:1.55; margin:0; }
.home-section { font-size:1.2rem; font-weight:800; color:#102747; margin:.75rem 0 .8rem; }
@media(max-width:850px) { .block-container { padding:1.2rem .85rem; } .page-title { font-size:1.85rem; } .block-container::before { width:70%; } }
</style>
""", unsafe_allow_html=True)

try:
    API_URL = st.secrets["API_URL"].rstrip("/")
    API_TOKEN = st.secrets["API_TOKEN"]
    API_CONFIGURED = True
except (KeyError, FileNotFoundError):
    API_URL = API_TOKEN = ""
    API_CONFIGURED = False

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">✺</div><div class="brand-name">ZELLIGE</div><div class="brand-sub">AI STUDIO</div></div>', unsafe_allow_html=True)
    if 'page' not in st.session_state:
        st.session_state.page = 'Accueil'
    for label, icon, key in [
        ('Accueil', '⌂', 'nav_home'),
        ('Générateur d’images', '▧', 'nav_generator'),
        ('À propos du projet', '●', 'nav_about'),
    ]:
        if st.button(f'{icon}  {label}', key=key, use_container_width=True):
            st.session_state.page = label
            st.rerun()
    st.markdown('<div class="sidebar-rule"></div><div class="sidebar-powered">Propulsé par ⚡<br><b>Stable Diffusion +<br>LoRA</b></div><div class="sidebar-ornament">✧</div>', unsafe_allow_html=True)

active_key = {'Accueil':'nav_home', 'Générateur d’images':'nav_generator', 'À propos du projet':'nav_about'}[st.session_state.page]
st.markdown(f'<style>[data-testid="stSidebar"] .st-key-{active_key} button {{ background:linear-gradient(90deg,#d9a849,#a97321); color:white; }}</style>', unsafe_allow_html=True)

st.markdown('<div class="page-title">Zellige AI Studio <span>✦</span></div><div class="page-subtitle">Créez vos propres motifs géométriques marocains avec l’intelligence artificielle.</div>', unsafe_allow_html=True)

if st.session_state.page == 'Accueil':
    st.markdown('<div class="home-hero"><h2>Découvrez le zellige marocain</h2><p>Le zellige est un art qui assemble des pièces de céramique émaillée découpées à la main pour former des mosaïques géométriques. Ce studio vous invite à explorer ses couleurs et ses motifs avec un modèle de génération d’images adapté au zellige marocain.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="home-section">Explorez les motifs</div>', unsafe_allow_html=True)
    cards = [
        ('✳', 'Motifs étoilés', 'Les étoiles rayonnantes, souvent à huit branches, structurent des compositions symétriques.'),
        ('◇', 'Géométrie entrelacée', 'Carrés, losanges et polygones se répètent et s’assemblent en mosaïques continues.'),
        ('▤', 'Frises et bordures', 'Des bandes répétitives encadrent les panneaux muraux, les fontaines et les sols de cour.'),
    ]
    cols = st.columns(3, gap='medium')
    for col, (symbol, title, description) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="home-card"><div class="symbol">{symbol}</div><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="home-section">Créez votre propre motif</div>', unsafe_allow_html=True)
    st.write('Décrivez un motif ou un intérieur marocain, choisissez l’un des six adaptateurs LoRA et réglez son intensité avant de générer une image avec le GPU Colab.')
    if st.button('✦ Ouvrir le générateur d’images', type='primary'):
        st.session_state.page = 'Générateur d’images'
        st.rerun()
    st.markdown('Pour en savoir plus : [mosaïques géométriques marocaines — The Met](https://www.metmuseum.org/es/learn/educators/curriculum-resources/art-of-the-islamic-world/unit-three/featured-works-of-art/image-12) · [panneau de zellige — Museum With No Frontiers](https://ceramics.museumwnf.org/database-item/mwnf3/objects/ISL/ma/Mus01_C/31/en/)')
    st.stop()

if st.session_state.page == 'À propos du projet':
    with st.container(border=True):
        st.markdown('### À propos du projet')
        st.write('Zellige AI Studio crée des motifs inspirés du Maroc avec Stable Diffusion 1.5 et six adaptateurs LoRA entraînés sur des images de zellige.')
        st.write('Choisissez un adaptateur, décrivez une image et lancez sa génération sur le GPU Colab connecté.')
    st.stop()

left, right = st.columns([1.05, 1], gap="small")
with left:
    with st.container(border=True):
        st.markdown('<div class="section-heading"><span class="number">01</span>Décrivez votre création</div>', unsafe_allow_html=True)
        prompt = st.text_area('✧ Description de l’image', value='Intérieur élégant d’un riad marocain, murs décorés de zellige turquoise et bleu cobalt, arches en plâtre sculpté, lumière naturelle douce, photographie réaliste', height=95, max_chars=1000)
        negative_prompt = st.text_area('✧ Éléments à éviter', placeholder='Flou, géométrie déformée, faible qualité...', height=72, max_chars=1000)
        st.markdown('<div class="section-heading"><span class="number">02</span>Paramètres de génération</div>', unsafe_allow_html=True)
        checkpoints = {'Rang 4 — Étape 125':'rank-4/step-0125','Rang 4 — Étape 250':'rank-4/step-0250','Rang 8 — Étape 125':'rank-8/step-0125','Rang 8 — Étape 250':'rank-8/step-0250','Rang 16 — Étape 125':'rank-16/step-0125','Rang 16 — Étape 250':'rank-16/step-0250'}
        a, b = st.columns(2, gap='medium')
        with a:
            selected_checkpoint = st.selectbox('⚙ Adaptateur entraîné', list(checkpoints), index=5)
        with b:
            strength = st.slider('▣ Intensité LoRA', 0.0, 1.5, 0.8, 0.05)
        steps = st.slider('▦ Étapes de génération', 10, 60, 30, 1)
        a, b = st.columns(2, gap='medium')
        with a:
            seed = st.number_input('♢ Graine aléatoire', 0, 2147483647, 42, 1)
        with b:
            image_count = st.selectbox('▣ Nombre d’images', [1, 2, 3, 4])
        generate = st.button('✦ Générer un zellige', type='primary', use_container_width=True)

with right:
    with st.container(border=True):
        st.markdown('<div class="section-heading"><span class="check">✓</span>Votre création</div>', unsafe_allow_html=True)
        if generate:
            if not API_CONFIGURED:
                st.error('Configuration de l’API absente. Vérifiez .streamlit/secrets.toml.')
            elif not prompt.strip():
                st.warning('Saisissez d’abord une description.')
            else:
                data = {'prompt':prompt.strip(),'negative_prompt':negative_prompt.strip(),'checkpoint':checkpoints[selected_checkpoint],'strength':strength,'steps':steps,'seed':int(seed),'image_count':image_count}
                try:
                    with st.spinner('Création de votre image sur le GPU Colab...'):
                        response = requests.post(f'{API_URL}/generate', json=data, headers={'Authorization':f'Bearer {API_TOKEN}','X-Pinggy-No-Screen':'1'}, timeout=600)
                    if response.status_code == 200:
                        st.session_state['last_result'] = response.json()
                        st.session_state['last_checkpoint'] = selected_checkpoint
                    elif response.status_code == 401:
                        st.error('Authentification refusée. Vérifiez le token API dans secrets.toml.')
                    else:
                        st.error(f'Erreur de l’API ({response.status_code}) : {response.text[:500]}')
                except requests.exceptions.Timeout:
                    st.error('La génération a dépassé le délai prévu. Vérifiez que la session Colab est active.')
                except requests.exceptions.ConnectionError:
                    st.error('Connexion à l’API Colab impossible. Vérifiez l’URL du tunnel et la session Colab.')
                except Exception as error:
                    st.error(f'Erreur inattendue : {error}')
        result = st.session_state.get('last_result')
        if result:
            st.success('Image générée avec succès !')
            st.markdown(f'<div class="result-meta">◷ &nbsp;Adaptateur : {st.session_state.get("last_checkpoint", "")} | Étapes : {result["steps"]} | Durée : {result["elapsed_seconds"]} s</div>', unsafe_allow_html=True)
            for index, image_data in enumerate(result.get('images', [])):
                image_bytes = base64.b64decode(image_data)
                st.image(Image.open(BytesIO(image_bytes)).convert('RGB'), use_container_width=True)
                st.download_button(f'Télécharger l’image {index + 1}', image_bytes, file_name=f'zellige_{result["seeds"][index]}.png', mime='image/png', key=f'download_{index}')
        elif not generate:
            st.markdown('<div class="empty-result"><div class="star">✦</div><strong>Votre création commence ici</strong><span>Décrivez un motif marocain, puis lancez la génération.</span></div>', unsafe_allow_html=True)
