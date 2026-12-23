"""Create a concise oral-defense revision PDF for the Zellige project."""

from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Spacer, PageBreak

from build_report import (
    REPORTS, ASSETS, BLUE, NAVY, GREY, p, bullet, fit_image,
    make_table, decorate_page, styles,
)

OUTPUT = REPORTS / "fiche_revision_soutenance_zellige.pdf"
styles.add(ParagraphStyle(name="RevisionCover", fontName="Arial-Bold", fontSize=22, leading=29,
                          textColor=NAVY, alignment=TA_CENTER, spaceAfter=16))
styles.add(ParagraphStyle(name="RevisionSub", fontName="Arial", fontSize=11, leading=16,
                          textColor=GREY, alignment=TA_CENTER, spaceAfter=10))


def section(title):
    return p(title, "SectionCustom")


def sub(title):
    return p(title, "SubsectionCustom")


def quote(text):
    return p("<b>À dire :</b> « " + text + " »")


def build():
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=1.7 * cm,
                            leftMargin=1.7 * cm, topMargin=1.55 * cm, bottomMargin=1.45 * cm,
                            title="Fiche de révision — Soutenance Zellige AI Studio",
                            author="Sahri Zaid, Lamkhalkhal Hicham, Mohamed Ait Kajate")
    page_width = A4[0] - 3.4 * cm
    story = []

    # Page 1: speaking map.
    story += [Spacer(1, 1.0 * cm), p("FICHE DE RÉVISION", "CoverKicker"),
              p("Soutenance du projet<br/>Zellige AI Studio", "RevisionCover"),
              p("Projet 5 — Adapter un modèle texte-image avec LoRA", "RevisionSub"),
              p("Sahri Zaid · Lamkhalkhal Hicham · Mohamed Ait Kajate<br/>Année universitaire 2026–2027", "RevisionSub"),
              Spacer(1, .55 * cm), section("Le message central en 30 secondes"),
              quote("Nous avons spécialisé Stable Diffusion 1.5 au zellige marocain avec LoRA. Nous avons constitué 21 images autorisées, entraîné six adaptateurs et relié une interface Streamlit à une API Colab sur GPU. La génération fonctionne ; la comparaison complète de qualité et de surapprentissage reste à terminer."),
              section("Déroulé conseillé : 8 à 10 minutes"),
              make_table([
                  ["Temps", "Partie", "À montrer"],
                  ["0:00–1:00", "Problème et objectif", "Page de garde, introduction"],
                  ["1:00–2:30", "Images et préparation", "Manifest, licences, séparation 15/6"],
                  ["2:30–4:30", "LoRA et entraînement", "Rangs 4/8/16, étapes 125/250"],
                  ["4:30–6:00", "Architecture", "Streamlit → tunnel → API → GPU"],
                  ["6:00–8:00", "Démonstration", "Un prompt, 10 étapes, une image"],
                  ["8:00–10:00", "Résultats et limites", "Tests, image obtenue, conclusion honnête"],
              ], [2.2 * cm, 5.4 * cm, page_width - 7.6 * cm]),
              Spacer(1, .4 * cm), p("Règle de présentation : distinguer ce qui a été exécuté, ce qui est prévu par le protocole et ce qui n’a pas encore été mesuré.", "SmallCustom")]
    story.append(PageBreak())

    # Page 2: complete answers to the three opening questions.
    story += [section("Avant de commencer : architecture, entraînement et modèles"),
              sub("1. Quelle est l’architecture du projet ?"),
              quote("L’interface Streamlit fonctionne sur le PC. Elle envoie les paramètres par un tunnel HTTPS Pinggy à une API FastAPI exécutée dans Google Colab. L’API charge Stable Diffusion 1.5 et l’adaptateur LoRA choisi, génère l’image sur le GPU Tesla T4, puis la renvoie à l’interface. Les adaptateurs sont conservés dans Google Drive."),
              make_table([
                  ["Composant", "Fonction pendant la démonstration"],
                  ["Streamlit — PC", "Saisie du prompt, choix de la LoRA, intensité, étapes, graine ; affichage et téléchargement."],
                  ["Tunnel Pinggy", "Adresse HTTPS temporaire reliant le PC à la session Colab."],
                  ["FastAPI — Colab", "Contrôle du token, validation de la requête et lancement de la génération."],
                  ["GPU Tesla T4", "Exécution du modèle texte-image et création de l’image 512 × 512."],
                  ["Google Drive", "Conservation des six fichiers de poids LoRA."],
              ], [4.2 * cm, page_width - 4.2 * cm]),
              Spacer(1, .18 * cm), sub("2. Comment se déroule l’entraînement ?"),
              bullet("Préparer 21 images de zellige marocain en 512 × 512, avec licences, sources et légendes ; 15 images servent à l’entraînement et 6 restent réservées au test."),
              bullet("Garder les poids de Stable Diffusion 1.5 gelés ; entraîner de petites matrices LoRA sur les projections d’attention du UNet. L’encodeur de texte et le VAE restent gelés."),
              bullet("Exécuter un pilote de rang 4 pendant 250 mises à jour, puis trois trajectoires de rang 4, 8 et 16 avec sauvegardes aux étapes 125 et 250."),
              p("Une étape correspond à une mise à jour des paramètres LoRA. Le rang définit la taille de cette adaptation. Le pilote T4 documenté a duré 468,3 s au total, dont 396,5 s d’entraînement.", "SmallCustom"),
              sub("3. Quels modèles sont utilisés ?"),
              p("Le modèle de base est <b>Stable Diffusion 1.5</b>. Les six variantes ne sont pas six modèles complets : ce sont <b>six adaptateurs LoRA</b> chargés sur la même base. Dans l’interface, leur intensité est réglée au moment de la génération ; elle ne change pas leur rang d’entraînement."),
              make_table([
                  ["Rang LoRA", "Checkpoints disponibles"],
                  ["4", "125 et 250 étapes"],
                  ["8", "125 et 250 étapes"],
                  ["16", "125 et 250 étapes"],
              ], [4.2 * cm, page_width - 4.2 * cm]),
              p("Si l’on demande le meilleur modèle : la comparaison complète des six adaptateurs n’est pas terminée. Une génération réussie ne suffit pas à désigner un rang supérieur.", "SmallCustom")]
    story.append(PageBreak())

    # Page 3: data requirements.
    story += [section("1. Expliquer le jeu de données pas à pas"),
              sub("Choix du domaine"),
              quote("Le cahier des charges demande un seul domaine précis. Nous avons choisi le zellige marocain, en ciblant les mosaïques et motifs géométriques plutôt que de mélanger plusieurs concepts."),
              sub("Sources, droits et légendes"),
              bullet("21 photographies issues de Wikimedia Commons : la fourchette demandée est de 20 à 50."),
              bullet("Source, auteur, licence et légende conservés pour chaque image dans data/manifest.jsonl et data/ATTRIBUTION.md."),
              bullet("Les légendes décrivent les couleurs, formes et cadrages visibles ; elles servent de lien entre texte et image."),
              quote("Nous n’avons pas seulement collecté des images : nous avons documenté leurs droits et ce que chacune représente."),
              sub("Préparation et nettoyage"),
              bullet("Recadrage si nécessaire, conversion RGB et redimensionnement en 512 × 512."),
              bullet("Exclusion des photos hors sujet ou avec filigrane ; contrôle des doublons par empreintes et dHash, complété par une revue visuelle."),
              bullet("Les décisions d’exclusion sont consignées dans data/curation_decisions.json."),
              sub("Entraînement et généralisation"),
              bullet("15 images servent à l’entraînement ; 6 images sont réservées au test et n’entrent pas dans la boucle d’apprentissage."),
              bullet("Les groupes de motifs proches sont séparés pour éviter une fuite entre entraînement et test."),
              quote("Le test cherche à savoir si le modèle répond à de nouvelles descriptions, au lieu de simplement reproduire les exemples vus pendant l’entraînement."),
              p("Question probable : pourquoi seulement 21 images ? Réponse : cela respecte le cahier des charges et permet un pilote, mais ce nombre limite la portée des conclusions sur toute la tradition du zellige.", "SmallCustom")]
    story.append(PageBreak())

    # Page 3: method and evaluation.
    story += [section("2. Expliquer LoRA, les rangs et les étapes"),
              make_table([
                  ["Notion", "Explication simple"],
                  ["Prompt", "Description textuelle de l’image souhaitée."],
                  ["LoRA", "Petite adaptation entraînable ajoutée à un modèle préentraîné ; les poids de la base restent gelés."],
                  ["Rang", "Taille de l’adaptation. Un rang plus grand entraîne davantage de paramètres ; il n’est pas automatiquement meilleur."],
                  ["Intensité", "Poids de l’adaptateur pendant la génération ; ce réglage est distinct du rang choisi pendant l’entraînement."],
                  ["Graine", "Point de départ aléatoire que l’on fixe pour rendre les comparaisons plus cohérentes."],
              ], [3 * cm, page_width - 3 * cm]),
              Spacer(1, .25 * cm), sub("Ce qui a été entraîné"),
              bullet("Modèle de base : Stable Diffusion 1.5 ; LoRA appliquée aux projections d’attention du UNet."),
              bullet("Pilote : rang 4, 250 mises à jour sur Tesla T4 ; durée totale documentée de 468,3 s."),
              bullet("Campagne courte : rangs 4, 8 et 16 ; checkpoints aux étapes 125 et 250, soit six adaptateurs."),
              bullet("Une seule graine d’entraînement : les constats resteront exploratoires."),
              sub("Comment comparer les adaptateurs ?"),
              bullet("Utiliser les mêmes prompts, graines et paramètres de génération pour tous les checkpoints et le modèle de base."),
              bullet("Respect du texte : similarité CLIP et notes humaines ; qualité : symétrie, couleurs, régularité et artefacts."),
              bullet("Coût : temps, mémoire et taille des adaptateurs ; surapprentissage : proximité avec le train et perte de diversité."),
              quote("Nous avons produit les six adaptateurs, mais les tableaux comparatifs complets ne sont pas finalisés. Nous ne pouvons donc pas annoncer un meilleur rang sur une seule image."),
              p("À éviter devant le jury : confondre rang et intensité, additionner les temps de checkpoints d’une même trajectoire, ou présenter une génération réussie comme une preuve de supériorité.", "SmallCustom")]
    story.append(PageBreak())

    # Page 4: demo, evidence and questions.
    story += [section("3. Présenter la démonstration"),
              p("Architecture à expliquer : Streamlit sur le PC → tunnel HTTPS Pinggy → API FastAPI dans Google Colab → Stable Diffusion 1.5 et LoRA sur GPU Tesla T4. Google Drive conserve les six adaptateurs."),
              fit_image(ASSETS / "02_generateur.png", page_width, 8.4 * cm),
              p("Figure 1 – L’interface utilisée pendant la démonstration.", "CaptionCustom"),
              sub("Séquence à effectuer devant le professeur"),
              bullet("Avant la séance : lancer Colab sur GPU, monter Google Drive et exécuter le notebook jusqu’à « Tunnel prêt »."),
              bullet("Reporter la nouvelle URL Pinggy et le nouveau token dans .streamlit/secrets.toml ; lancer Streamlit sur le PC."),
              bullet("Dans l’interface : saisir un prompt, garder une image, choisir 10 étapes et lancer la génération."),
              bullet("Montrer le résultat et expliquer que le même prompt peut être testé avec d’autres adaptateurs."),
              p("Preuves déjà obtenues : 21 images validées ; 19 tests locaux exécutés avec un test ML facultatif ignoré ; API /health et /generate ayant répondu HTTP 200 ; image générée et sauvegardée localement.", "SmallCustom"),
              p("Si le tunnel expire : utiliser les captures du rapport principal et outputs/pinggy_connection_test.png. Dire clairement qu’il s’agit d’une preuve enregistrée d’une exécution antérieure.", "SmallCustom")]
    story.append(PageBreak())

    # Page 5: FAQ and conclusion.
    story += [section("4. Questions probables du jury"),
              make_table([
                  ["Question", "Réponse courte"],
                  ["Pourquoi LoRA ?", "Pour adapter un grand modèle avec peu de paramètres entraînables, sans réentraîner toute la base."],
                  ["Pourquoi le zellige ?", "C’est un domaine visuel précis et cohérent, adapté à une étude de spécialisation."],
                  ["Pourquoi 21 images ?", "Le cahier des charges prévoit 20 à 50 images ; 21 conviennent pour un pilote, avec une limite de représentativité."],
                  ["Pourquoi 6 images de test ?", "Elles respectent la réserve recommandée de 5 à 10 et servent à contrôler la généralisation."],
                  ["Que signifie rang 16 ?", "Une adaptation LoRA plus grande que les rangs 4 ou 8 ; sa qualité doit être mesurée, pas présumée."],
                  ["Quel est le meilleur rang ?", "Impossible à conclure honnêtement avant la comparaison complète sur prompts et graines identiques."],
                  ["Comment voir le surapprentissage ?", "Chercher des copies proches du train, moins de diversité et des échecs sur de nouveaux prompts."],
                  ["Que se passe-t-il sans Colab ?", "L’interface reste visible, mais la génération distante nécessite l’API GPU et un tunnel actif."],
              ], [5.0 * cm, page_width - 5.0 * cm]),
              Spacer(1, .45 * cm), sub("Conclusion orale à retenir"),
              quote("Nous avons validé les données, entraîné plusieurs LoRA et fait fonctionner la génération de bout en bout. Pour choisir le meilleur adaptateur, il reste à terminer une évaluation commune du respect du texte, du coût et du surapprentissage. Notre résultat principal aujourd’hui est une chaîne technique reproductible et un protocole de comparaison explicite."),
              sub("Trois dernières vérifications avant la soutenance"),
              bullet("Colab affiche les six adaptateurs disponibles, un GPU actif et « Tunnel prêt »."),
              bullet("Streamlit utilise l’URL et le token de cette même session ; une génération courte fonctionne."),
              bullet("Le rapport principal, cette fiche et l’image de secours s’ouvrent sans connexion réseau."),
              p("Sources de révision : README.md ; docs/ANALYSE_CAHIER_DES_CHARGES.md ; docs/PILOTE_T4_ET_CAMPAGNE_COURTE.md ; data/ATTRIBUTION.md ; rapport_zellige_ai_studio.pdf.", "SmallCustom")]

    doc.build(story, onFirstPage=decorate_page, onLaterPages=decorate_page)
    print(f"Fiche créée : {OUTPUT}")


if __name__ == "__main__":
    build()
