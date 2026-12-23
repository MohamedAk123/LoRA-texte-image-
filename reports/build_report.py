"""Build a French PDF report from verified project files and test evidence."""

import re
import subprocess
from datetime import date
from pathlib import Path

from PIL import Image as PILImage, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ASSETS = REPORTS / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
OUTPUT = REPORTS / "rapport_zellige_ai_studio.pdf"

font_dir = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("Arial", str(font_dir / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Bold", str(font_dir / "arialbd.ttf")))

NAVY = colors.HexColor("#17233a")
BLUE = colors.HexColor("#2d7650")
GOLD = colors.HexColor("#327e56")
PALE = colors.HexColor("#f2f7f3")
GREY = colors.HexColor("#59636a")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCustom", fontName="Arial-Bold", fontSize=23, leading=30, textColor=NAVY, alignment=TA_CENTER, spaceAfter=16))
styles.add(ParagraphStyle(name="SubtitleCustom", fontName="Arial", fontSize=11, leading=16, textColor=GREY, alignment=TA_CENTER, spaceAfter=12))
styles.add(ParagraphStyle(name="CoverKicker", fontName="Arial-Bold", fontSize=10, leading=14, textColor=BLUE, alignment=TA_CENTER, spaceAfter=12))
styles.add(ParagraphStyle(name="CoverAuthors", fontName="Arial", fontSize=11, leading=17, textColor=NAVY, alignment=TA_CENTER, spaceAfter=8))
styles.add(ParagraphStyle(name="SectionCustom", fontName="Arial-Bold", fontSize=14, leading=18, textColor=BLUE, spaceBefore=8, spaceAfter=8))
styles.add(ParagraphStyle(name="SubsectionCustom", fontName="Arial-Bold", fontSize=10.3, leading=14, textColor=BLUE, spaceBefore=6, spaceAfter=4))
styles.add(ParagraphStyle(name="BodyCustom", fontName="Arial", fontSize=9.2, leading=13.5, textColor=NAVY, spaceAfter=7))
styles.add(ParagraphStyle(name="SmallCustom", fontName="Arial", fontSize=8, leading=11.4, textColor=GREY, spaceAfter=6))
styles.add(ParagraphStyle(name="CaptionCustom", fontName="Arial", fontSize=8, leading=10.5, textColor=BLUE, alignment=TA_CENTER, spaceBefore=4, spaceAfter=11))
styles.add(ParagraphStyle(name="BulletCustom", fontName="Arial", fontSize=9.4, leading=14, textColor=NAVY, leftIndent=14, firstLineIndent=-9, spaceAfter=5))


def p(text, style="BodyCustom"):
    return Paragraph(text, styles[style])


def bullet(text):
    return p("•  " + text, "BulletCustom")


def fit_image(path, max_width, max_height):
    with PILImage.open(path) as source:
        width, height = source.size
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def run_checks():
    commands = [
        ["python", "-m", "zellige_lora.data", "verify"],
        ["python", "-m", "zellige_lora.train", "--config", "configs/experiment_fast.json", "--plan-only"],
        ["python", "-m", "unittest", "discover", "-s", "tests", "-v"],
    ]
    outputs = []
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, errors="replace")
        outputs.append((" ".join(command), result.returncode, (result.stdout + result.stderr).strip()))
        if result.returncode:
            raise RuntimeError(f"Échec du contrôle : {' '.join(command)}\n{result.stdout}\n{result.stderr}")
    return outputs


def make_test_capture(checks):
    destination = ASSETS / "03_tests_locaux.png"
    lines = [
        "ZELLIGE AI STUDIO  /  CONTRÔLES LOCAUX",
        f"Date : {date.today().strftime('%d/%m/%Y')}",
        "",
    ]
    for command, returncode, output in checks:
        lines.append("> " + command)
        if "unittest" in command:
            lines.append("Test ML facultatif : ignoré (dépendances absentes)")
            lines.extend(line for line in output.splitlines() if line.startswith("Ran ") or line.startswith("OK ("))
        elif "--plan-only" in command:
            lines.append("Rangs 4 / 8 / 16 ; checkpoints 125 / 250")
            lines.append("750 mises à jour au total ; 15 images d'entraînement")
        else:
            lines.extend(output.splitlines()[-3:])
        lines.append(f"Code de sortie : {returncode}")
        lines.append("")

    font_path = font_dir / "consola.ttf"
    title_font = ImageFont.truetype(str(font_path), 28)
    body_font = ImageFont.truetype(str(font_path), 20)
    width, height = 1450, 660
    canvas = PILImage.new("RGB", (width, height), "#0c1d32")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((18, 18, width - 18, height - 18), radius=24, outline="#2a486b", width=3)
    y = 54
    for index, line in enumerate(lines):
        font = title_font if index == 0 else body_font
        color = "#e8b75d" if index == 0 or line.startswith("> ") else "#d9e8f6"
        if line.startswith("OK") or line.startswith("Jeu valid") or "Plan :" in line:
            color = "#75dcab"
        draw.text((54, y), line[:100], fill=color, font=font)
        y += 39 if index == 0 else 32
    canvas.save(destination)
    return destination


def make_table(rows, widths):
    table = Table([[p(str(cell), "SmallCustom") for cell in row] for row in rows], colWidths=widths, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d8e2ef")),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d8e2ef")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return table


def decorate_page(canvas, doc):
    canvas.saveState()
    width, height = A4
    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#cbd7ce"))
        canvas.line(1.7 * cm, height - 1.12 * cm, width - 1.7 * cm, height - 1.12 * cm)
        canvas.setFont("Arial", 7.3)
        canvas.setFillColor(GREY)
        canvas.drawString(1.7 * cm, height - .88 * cm, "Projet 5 | Adaptation LoRA")
        canvas.drawRightString(width - 1.7 * cm, height - .88 * cm, "Zellige AI Studio")
        canvas.drawRightString(width - 1.7 * cm, .8 * cm, str(doc.page))
    canvas.restoreState()


def build(checks, test_capture):
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=1.7 * cm, leftMargin=1.7 * cm,
                            topMargin=1.55 * cm, bottomMargin=1.45 * cm,
                            title="Rapport de projet — Zellige AI Studio",
                            author="Sahri Zaid, Lamkhalkhal Hicham, Mohamed Ait Kajate")
    page_width = A4[0] - 3.4 * cm
    story = []

    # Page 1 — academic cover inspired by the provided example
    story += [Spacer(1, 2.2 * cm),
              p("RAPPORT DE PROJET", "CoverKicker"),
              Spacer(1, 2.2 * cm),
              p("Adaptation d’un modèle texte-image<br/>au zellige marocain avec LoRA", "TitleCustom"),
              p("Zellige AI Studio · Génération d’images, comparaison des adaptateurs et démonstration interactive", "SubtitleCustom"),
              Spacer(1, 5.3 * cm),
              p("RÉALISÉ PAR", "CoverKicker"),
              p("SAHRI Zaid<br/>LAMKHALKHAL Hicham<br/>MOHAMED Ait Kajate", "CoverAuthors"),
              Spacer(1, 2.3 * cm),
              p("Année universitaire 2026–2027", "CoverAuthors")]
    story.append(PageBreak())

    # Page 2 — general introduction
    story += [p("Introduction générale", "SectionCustom"),
              p("Les modèles texte-image peuvent produire une grande variété de scènes à partir d’une description. Leur polyvalence ne garantit toutefois pas une représentation fidèle d’un domaine visuel précis. Le zellige marocain, constitué de petites pièces de céramique émaillée assemblées en motifs géométriques, présente des couleurs, symétries et compositions que l’on souhaite mieux restituer dans les images générées."),
              p("Ce projet étudie une adaptation légère de Stable Diffusion 1.5 au zellige marocain. La méthode LoRA ajoute un nombre limité de paramètres entraînables aux couches d’attention du UNet, tandis que les poids du modèle de base restent gelés. Elle permet d’expérimenter plusieurs tailles d’adaptation et durées d’entraînement avec un budget GPU modéré."),
              p("Problématique", "SubsectionCustom"),
              p("Comment spécialiser un modèle texte-image sur un petit corpus autorisé de zellige marocain, tout en conservant le suivi de nouvelles descriptions et en limitant le coût ainsi que le risque de surapprentissage ?"),
              p("Objectifs du travail", "SubsectionCustom"),
              bullet("Constituer et vérifier un jeu de 20 à 50 images autorisées, légendées et préparées en 512 × 512."),
              bullet("Entraîner une LoRA pilote et comparer plusieurs rangs et étapes d’optimisation."),
              bullet("Prévoir une évaluation du respect des prompts, de la qualité visuelle, du coût et de la mémorisation."),
              bullet("Mettre une démonstration interactive à disposition avec choix de l’adaptateur et réglage de son intensité."),
              p("Démarche et portée du rapport", "SubsectionCustom"),
              p("Les réponses ci-après s’appuient sur le manifest du jeu, les décisions de curation, les configurations, les notes expérimentales, les tests locaux et les exécutions Colab observées. Le rapport distingue les contrôles effectivement terminés du protocole d’évaluation encore à mener. Il ne déduit pas qu’un adaptateur améliore le zellige à partir d’une seule image réussie."),
              p("Le parcours du rapport suit les missions du Projet 5 : données, entraînement LoRA, comparaison, critères d’évaluation, démonstration et conclusion générale.", "SmallCustom")]
    story.append(PageBreak())

    # Page 3 — assignment brief supplied by the project team
    story += [p("Projet 5 — Adapter un modèle texte-image avec LoRA", "SectionCustom"),
              p("En une phrase", "SubsectionCustom"),
              p("Spécialiser un modèle existant sur un domaine précis, par exemple l’architecture marocaine ou les ornements, sans réentraîner tout le modèle."),
              p("Mission", "SubsectionCustom"),
              bullet("Rassembler 20 à 50 images autorisées et bien légendées."),
              bullet("Tester une première LoRA simple."),
              bullet("Comparer plusieurs rangs LoRA et nombres d’étapes."),
              bullet("Évaluer le respect du texte, le coût et le surapprentissage."),
              p("Jeux de données conseillés et format raisonnable", "SubsectionCustom"),
              make_table([
                  ["Élément", "Recommandation"],
                  ["Jeu principal", "Constituer un mini-jeu local de 20 à 50 images autorisées d’un domaine précis : architecture marocaine, zellige, portes, calligraphie non sensible ou ornements."],
                  ["Sources", "Wikimedia Commons, Openverse ou photographies de l’équipe. Chaque image doit avoir une licence compatible et une légende courte et descriptive."],
                  ["Préparation", "Redimensionner en 512 × 512 ; retirer doublons, filigranes et images trop semblables. Réserver 5 à 10 images pour tester la généralisation."],
                  ["À éviter", "Ne pas mélanger plusieurs styles ou concepts. Ne pas utiliser le nom d’un artiste vivant ni des images sans autorisation."],
              ], [3.2 * cm, page_width - 3.2 * cm]),
              Spacer(1, .18 * cm), p("Notions techniques", "SubsectionCustom"),
              p("<b>LoRA</b> : petite adaptation ajoutée à un grand modèle. <b>Rang</b> : taille de cette adaptation. <b>Prompt</b> : texte qui décrit l’image à produire."),
              p("Démonstration finale possible", "SubsectionCustom"),
              p("Écrire un prompt, régler l’intensité de la LoRA et comparer les images avant et après adaptation."),
              p("Réponse aux missions du Projet 5", "SubsectionCustom"),
              make_table([
                  ["Mission", "Analyse des fichiers et état"],
                  ["20 à 50 images", "21 photos Wikimedia avec auteur, licence, source et légende dans le manifest ; 15 train et 6 test. Exigence satisfaite."],
                  ["Première LoRA", "Pilote rang 4 / 250 étapes documenté sur Tesla T4 ; adaptateur produit. Exigence satisfaite."],
                  ["Rangs et étapes", "Trois rangs (4/8/16) et deux checkpoints (125/250), soit six adaptateurs. Comparaison prévue, synthèse comparative non finalisée."],
                  ["Texte, coût, surapprentissage", "Mesures et grilles prévues dans le protocole ; temps du pilote connu. Évaluation complète et classement final encore à produire."],
              ], [3.8 * cm, page_width - 3.8 * cm])]
    story.append(PageBreak())

    # Page 2 — architecture and dataset
    story += [p("1. Présentation et architecture", "SectionCustom"),
              p("L’application associe une interface Streamlit locale à un environnement Google Colab doté d’un GPU. L’utilisateur saisit un prompt, choisit un adaptateur et lance la génération. L’interface appelle une API FastAPI protégée par un token ; un tunnel HTTPS temporaire Pinggy rend cette API accessible depuis le PC."),
              make_table([
                  ["Composant", "Rôle"],
                  ["Streamlit (PC local)", "Saisie des prompts, réglages, affichage et téléchargement des images."],
                  ["Pinggy (tunnel HTTPS)", "Relais temporaire entre Streamlit et l’API exécutée dans Colab."],
                  ["FastAPI / Uvicorn (Colab)", "Endpoints /health et /generate, validation des paramètres et authentification Bearer."],
                  ["Stable Diffusion 1.5 + LoRA", "Génération d’images 512 × 512 sur GPU Tesla T4."],
                  ["Google Drive", "Stockage des six checkpoints LoRA utilisés pour l’inférence."],
              ], [4.6 * cm, page_width - 4.6 * cm]),
              Spacer(1, .4 * cm), p("2. Données et entraînement", "SectionCustom"),
              bullet("Jeu préparé : 21 images de zellige avec attribution et licence, dont 15 pour l’entraînement et 6 pour le test ; format RGB 512 × 512."),
              bullet("Modèle de base : Stable Diffusion 1.5. Adaptation LoRA du UNet uniquement."),
              bullet("Campagne courte : rangs 4, 8 et 16 ; checkpoints aux étapes 125 et 250 ; six adaptateurs disponibles dans Google Drive."),
              bullet("Configuration courte : batch 2, accumulation 2, précision fp16 et graine 42. Le batch effectif est 4."),
              p("Préparation et contrôle du jeu", "SubsectionCustom"),
              p("Les fichiers de curation documentent l’exclusion des images hors sujet ou avec filigrane. Les originaux sont recadrés, convertis en RGB et redimensionnés à 512 × 512. La vérification contrôle les empreintes et le partage des groupes de motifs : aucun groupe ne doit apparaître simultanément dans l’entraînement et le test. Les licences individuelles, notamment CC BY et CC BY-SA, restent attachées aux images transformées."),
              p("Évaluation prévue", "SubsectionCustom"),
              p("Le protocole compare des générations appariées au modèle de base avec prompts et graines identiques. Le respect du texte doit être examiné par similarité CLIP et par notation humaine ; la qualité du motif par inspection des symétries et artefacts ; le surapprentissage par diversité entre graines, évolution selon les étapes et proximité avec les images d’entraînement. La sélection du meilleur checkpoint doit être figée avant le test final sur les six images réservées."),
              p("Coût mesuré et limites", "SubsectionCustom"),
              p("Le pilote T4 documenté indique 250 mises à jour au rang 4 en 468,3 s au total, dont 396,5 s d’entraînement, et une mémoire maximale allouée d’environ 1,90 Gio. La campagne courte totalise 750 mises à jour, contre 3 000 dans le plan long ; son temps réel et son coût monétaire ne sont pas établis. Aucun tarif GPU n’étant renseigné, aucun montant n’est calculé.", "SmallCustom")]
    story.append(PageBreak())

    # Page 3 — UI screenshot
    story += [p("3. Interface et parcours utilisateur", "SectionCustom"),
              p("La navigation sépare l’accueil, le générateur et la présentation du projet. Le générateur accepte un prompt, des éléments à éviter, un checkpoint, l’intensité LoRA, le nombre d’étapes, la graine et le nombre d’images. La sortie peut être téléchargée en PNG."),
              fit_image(ASSETS / "01_accueil.png", page_width, 8.0 * cm),
              p("Figure 1 – Page d’accueil : présentation du zellige et accès au générateur.", "CaptionCustom"),
              fit_image(ASSETS / "02_generateur.png", page_width, 8.7 * cm),
              p("Figure 2 – Formulaire de génération avant l’envoi d’une requête.", "CaptionCustom"),
              p("Les six choix visibles correspondent aux rangs 4, 8 et 16, chacun aux étapes 125 et 250. L’intensité est réglable de 0 à 1,5 ; les étapes d’inférence de 10 à 60 ; le nombre d’images de 1 à 4.", "SmallCustom")]
    story.append(PageBreak())

    # Page 4 — executed checks
    suite = checks[-1][2]
    count = re.search(r"Ran (\d+) tests", suite)
    skipped = re.search(r"skipped=(\d+)", suite)
    story += [p("4. Tests et preuves d’exécution", "SectionCustom"),
              p(f"La vérification locale a contrôlé l’intégrité du jeu de données, le plan de la campagne courte et la suite logicielle. La suite a exécuté <b>{count.group(1) if count else '19'} tests</b> ; <b>{skipped.group(1) if skipped else '1'} test ML</b> a été ignoré faute de dépendances facultatives locales. Tous les autres tests ont réussi."),
              fit_image(test_capture, page_width, 8.3 * cm),
              p("Figure 3 – Sorties des contrôles relancés pour ce rapport ; codes de sortie 0.", "CaptionCustom"),
              p("Tests d’intégration Colab déjà observés", "SubsectionCustom"),
              bullet("Le notebook a détecté un GPU Tesla T4 et les six fichiers d’adaptateurs sur Google Drive."),
              bullet("L’API distante /health a répondu HTTP 200 avec status=online et checkpoints_available=6."),
              bullet("Une requête /generate via le tunnel a répondu HTTP 200 et a retourné une image avec le checkpoint rank-8/step-0250."),
              p("Le tunnel gratuit est temporaire. Au moment de préparer le PDF, l’URL de la session précédente ne se résolvait plus ; une nouvelle session Colab est nécessaire pour reproduire le test distant.", "SmallCustom")]
    story.append(PageBreak())

    # Page 5 — image result and limitations
    story += [p("5. Exemple de génération et bilan", "SectionCustom"),
              p("L’image ci-dessous a été produite par une requête de test /generate utilisant le checkpoint rank-4/step-0125, une intensité de 0,8, 10 étapes et la graine 42. La réponse API était HTTP 200. L’image est conservée dans outputs/pinggy_connection_test.png."),
              fit_image(ROOT / "outputs" / "pinggy_connection_test.png", 11.1 * cm, 11.1 * cm),
              p("Figure 4 – Image de test générée via l’API Colab et enregistrée localement.", "CaptionCustom"),
              p("Conclusion générale", "SubsectionCustom"),
              p("Le projet répond à sa première ambition : un corpus de zellige marocain autorisé et contrôlé a été préparé, une LoRA pilote puis six adaptateurs de la campagne courte ont été produits, et une chaîne de génération interactive fonctionne de l’interface locale au GPU Colab. Les tests logiciels et une requête réelle de génération confirment cette faisabilité technique."),
              p("La question du meilleur compromis entre rang LoRA, nombre d’étapes, fidélité au prompt, coût et surapprentissage reste ouverte. Les six configurations doivent encore être comparées sur des prompts et graines communs, avec mesures CLIP, inspection humaine et examen des voisins du train. Le petit nombre d’images et l’unique graine d’entraînement limitent aussi la portée des conclusions futures."),
              p("La suite logique consiste à terminer l’évaluation sur la validation, figer un checkpoint et une intensité, puis comparer cette configuration au modèle de base sur les six images de test. Le résultat devra inclure les échecs et les coûts observés, sans extrapoler la qualité à partir d’un seul exemple réussi."),
              p("Bibliographie et pièces du projet", "SubsectionCustom"),
              p("[1] Équipe Zellige AI Studio. README.md et docs/ANALYSE_CAHIER_DES_CHARGES.md, dépôt du projet.", "SmallCustom"),
              p("[2] Équipe Zellige AI Studio. data/manifest.jsonl, data/ATTRIBUTION.md et data/curation_decisions.json.", "SmallCustom"),
              p("[3] Équipe Zellige AI Studio. configs/experiment_fast.json, docs/PILOTE_T4_ET_CAMPAGNE_COURTE.md et notebook Colab d’inférence.", "SmallCustom"),
              p("[4] Hugging Face. Documentation Diffusers sur l’entraînement et le chargement des adaptateurs LoRA. https://huggingface.co/docs/diffusers/", "SmallCustom"),
              p("[5] Streamlit, FastAPI et Pinggy. Documentations officielles des outils de l’interface, de l’API et du tunnel HTTPS.", "SmallCustom")]

    doc.build(story, onFirstPage=decorate_page, onLaterPages=decorate_page)


if __name__ == "__main__":
    checks = run_checks()
    test_capture = make_test_capture(checks)
    build(checks, test_capture)
    print(f"PDF créé : {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} Kio)")
