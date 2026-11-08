# Analyse du cahier des charges — Projet 5

## Objectif et périmètre

Spécialiser un modèle texte-image préentraîné sur **le zellige marocain**, domaine choisi par l'utilisateur. L'adaptation doit apprendre des caractéristiques du domaine tout en conservant la capacité à suivre des descriptions nouvelles. La réalisation se fait avec LoRA, sans réentraînement intégral du modèle. L'exécution GPU est prévue dans **Google Colab**, choix confirmé par l'utilisateur.

Il s'agit d'un projet expérimental : construire une chaîne fonctionnelle ne suffit pas à démontrer que l'adaptation améliore les images. Cette conclusion doit venir de mesures et d'une inspection visuelle après entraînement.

### Ajustement demandé après le pilote T4

Le pilote réel communiqué a effectué 250 mises à jour en 396,5 s de calcul, avec 71,8 s de préparation. La grille initiale ci-dessous (trois rangs jusqu'à 1 000 étapes) représenterait environ 79 minutes de calcul à cadence identique. Comme le cahier des charges n'impose ni les rangs exacts ni les nombres d'étapes, un **parcours court 4/8/16 × 125/250** est désormais proposé par défaut dans le notebook.

Ce parcours contient six configurations issues de trois trajectoires de 250 mises à jour, soit 750 mises à jour au total. Il conserve résolution, données, prompts, taux d'apprentissage et batch effectif 4. Le batch physique passe de 1 à 2 et l'accumulation de 4 à 2 ; cela peut améliorer le débit, au prix d'une mémoire plus élevée. Le gain réel doit être mesuré. L'étude reste limitée à la plage 125–250 : elle ne démontre pas le comportement des entraînements plus longs. Le plan initial documenté ci-dessous reste disponible comme extension.

Le chargement et les estimations de durée deviennent visibles dans Colab via un sous-processus non tamponné dont les sorties sont relayées. Une interruption termine ce sous-processus. Un processus par rang libère sa mémoire à la fin. La révision SHA fixée du modèle est utilisée directement, sans requête de résolution inutile.

Référence pour le batch effectif : [accumulation des gradients — Hugging Face Accelerate](https://huggingface.co/docs/accelerate/en/usage_guides/gradient_accumulation). Le temps de 20 minutes pour le parcours court est une extrapolation des mesures fournies, pas un benchmark de la nouvelle configuration.

## Exigences et preuves attendues

| Exigence du document | Réalisation retenue | Preuve de conformité |
|---|---|---|
| Un domaine précis, sans mélange de styles/concepts | Photographies de motifs et panneaux de zellige marocain ; exclusion des portraits d'artisans, vues larges et pavés ordinaires | Manifest et décisions de curation |
| 20 à 50 images autorisées | 21 photographies sélectionnées sur Wikimedia Commons | URL source, auteur, licence et métadonnées conservés individuellement |
| Légendes courtes et descriptives | Une légende anglaise par image, décrivant les couleurs, formes et cadrage visibles | `data/manifest.jsonl` ; aucun nom d'artiste dans les légendes |
| 512 × 512 | Orientation EXIF corrigée, RGB, recadrage documenté et redimensionnement | Contrôle des 21 fichiers préparés |
| Supprimer doublons, filigranes et images trop semblables | Exclusion des images avec filigrane visible ; empreinte de pixels et distance dHash ; revue visuelle | `data/curation_decisions.json`, vérificateur et tests |
| Réserver 5 à 10 images | 6 images de test, 15 d'entraînement | Métadonnées distinctes ; groupes de motifs non partagés |
| Tester une LoRA simple | Pilote de rang 4 pendant 250 étapes d'optimisation | Adaptateur, journal de perte et quatre images de vérification après exécution GPU |
| Comparer plusieurs rangs et nombres d'étapes | Rangs 4, 8, 16 ; checkpoints 250, 500, 1 000 | Neuf configurations issues de trois trajectoires |
| Respect du texte | Comparaison appariée avec le modèle de base, similarité texte-image CLIP et notes humaines | CSV des mesures et grille de notation |
| Coût | Temps cumulé, mémoire allouée/réservée, nombre de paramètres, taille du fichier ; coût monétaire si tarif renseigné | `metrics.json` et `training_costs.csv` |
| Surapprentissage | Évolution selon les étapes ; voisins proches du train ; diversité, nouvelles compositions et test final | Planches de voisins, notes humaines, résultats du test |
| Démo possible | Prompt, intensité LoRA et deux images avant/après avec même graine | Application Gradio et cellule Colab |

Les rangs, étapes, modèle, métriques et graines ci-dessus sont des **choix de réalisation**, pas des valeurs imposées par le cahier des charges. Le document impose la comparaison, pas une amélioration numérique minimale.

## Choix du modèle et principe LoRA

La base est Stable Diffusion 1.5, compatible avec le format 512 × 512 demandé. Sa révision est fixée dans `configs/experiment.json`. Les légendes anglaises sont un choix pratique lié à cette base ; la documentation et la démonstration restent en français.

Le modèle préentraîné conserve ses poids. Les projections d'attention du UNet reçoivent des matrices LoRA : `ΔW = (alpha / r) × B × A`. Pour une matrice de dimensions `d_out × d_in`, l'adaptation ajoute `r × (d_in + d_out)` paramètres, au lieu de mettre à jour toute la matrice. Ici, `alpha = r` : le facteur de normalisation reste constant entre rangs. Le VAE et l'encodeur de texte sont gelés.

L'intensité réglable de la démonstration multiplie la contribution de l'adaptateur au moment de générer. Le rang est choisi avant l'entraînement ; ces deux réglages ne représentent pas la même chose.

## Données et généralisation

Le jeu de départ comporte 21 images, ce qui respecte la fourchette demandée. Après réservation des six images de test, seulement quinze images servent à l'apprentissage : c'est un mini-jeu, pas un corpus représentatif de toute la tradition du zellige. Les détails anciens et usés restent dans le domaine et sont explicitement décrits dans les légendes.

La sélection privilégie le motif visible. Les panneaux du palais Badi sont regroupés pour éviter de répartir des éléments très proches entre train et test. Les autres groupes sont documentés dans le manifest. Le dHash est un filtre heuristique : il ne remplace pas l'examen des photographies et ne garantit pas l'absence de toute proximité visuelle.

Les six images de test sont fixées avant entraînement. Elles ne sont pas utilisées par la boucle d'apprentissage. Les descriptions de validation sont rédigées séparément. Le choix du rang, de l'étape et de l'intensité doit être enregistré **avant** l'évaluation finale sur les légendes du test.

La curation a été effectuée par l'assistant sur les images et métadonnées téléchargées. Une relecture par l'équipe permettra de confirmer la pertinence culturelle des légendes et l'absence d'erreurs difficiles à voir. L'attribution et les obligations des licences individuelles sont conservées dans `data/ATTRIBUTION.md` ; les images transformées gardent leur licence, notamment CC BY-SA.

## Protocole expérimental

1. Vérifier les images, leurs droits, les légendes, les doublons et le split.
2. Effectuer un pilote `r=4`, `250` étapes ; générer quatre images appariées (deux prompts, une graine, base et LoRA).
3. Vérifier que l'adaptateur se charge et que les images sont exploitables avant la campagne complète.
4. Entraîner trois trajectoires indépendantes aux rangs 4, 8 et 16, avec sauvegardes à 250, 500 et 1 000 étapes.
5. Générer les mêmes huit prompts avec trois graines, deux intensités et les neuf adaptateurs, plus une référence de base commune : **456 images**. Cette évaluation représente un coût de calcul supplémentaire, distinct de l'entraînement.
6. Comparer respect du texte, qualité des motifs, diversité et coût ; examiner les voisins du train. Choisir et figer une configuration.
7. Évaluer la base et cette configuration sur les six légendes de test avec trois graines : **36 images** à une intensité fixée.
8. Présenter la démonstration et un bilan qui inclut les cas d'échec.

Les graines de génération sont 123, 456 et 789. La sélection des images et le bruit de diffusion utilisent des générateurs dédiés pour conserver les mêmes tirages entre rangs. Même matériel, versions et paramètres sont nécessaires à une comparaison reproductible ; une identité bit à bit entre GPU différents n'est pas garantie.

Les trois niveaux d'étapes proviennent de checkpoints d'une même trajectoire par rang. Ils ne sont donc pas neuf répétitions indépendantes. Une seule graine d'entraînement est prévue à ce stade ; les conclusions resteront exploratoires. Les autres paramètres sont constants : batch 1, accumulation 4, learning rate 1e-4, alpha égal au rang et scheduler d'apprentissage constant.

Une étape correspond à une mise à jour de l'optimiseur après quatre présentations d'images. Avec quinze images et un tirage avec remise, 250/500/1 000 étapes correspondent à environ 67/133/267 passages équivalents. Cela justifie de surveiller attentivement le surapprentissage.

## Évaluation et limites d'interprétation

- **Respect du texte** : cosinus CLIP texte-image, différence appariée avec la base, puis note humaine de 1 à 5. CLIP ne vérifie pas chaque couleur ni la régularité des étoiles.
- **Qualité du motif** : note humaine de 1 à 5, inspection des joints, symétries, répétitions et artefacts.
- **Diversité** : comparer les trois graines d'un même prompt ; noter l'effondrement éventuel vers une composition répétée.
- **Surapprentissage** : forte ressemblance avec un exemple du train, perte de diversité, échec sur de nouvelles compositions et dégradation quand les étapes augmentent sont des signaux à croiser. Une proximité CLIP élevée n'est pas une preuve de copie.
- **Conservation du modèle** : deux prompts hors domaine, pomme et paysage, vérifient l'apparition indésirable de mosaïques.
- **Coût** : le temps total inclut chargement, cache et sauvegardes. Le temps de préparation et celui de la boucle d'optimisation sont séparés pour distinguer l'effet du téléchargement initial. Les temps des checkpoints sont cumulatifs : ne pas les additionner au sein d'une même trajectoire. La mémoire mesurée par PyTorch ne représente pas toute la consommation du système. Aucun montant n'est calculé sans tarif et devise.
- **FID** : non retenu comme indicateur principal sur un si petit échantillon.

## Livrables et état initial

Les données, le code, le protocole et le notebook sont fournis. Les poids LoRA, images générées par le modèle adapté, métriques GPU, notes humaines et conclusions expérimentales restent à produire dans Colab. Les tests sur un petit UNet aléatoire vérifient le mécanisme logiciel ; ils ne démontrent pas une amélioration sur le zellige.

## Sources techniques

- [Fiche du modèle Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
- [Guide LoRA Diffusers](https://huggingface.co/docs/diffusers/main/en/training/lora)
- [Exemple officiel Diffusers v0.35.1](https://github.com/huggingface/diffusers/blob/v0.35.1/examples/text_to_image/train_text_to_image_lora.py)
- [Chargement et pondération des adaptateurs](https://huggingface.co/docs/diffusers/main/using-diffusers/loading_adapters)
- [API imageinfo de MediaWiki](https://www.mediawiki.org/wiki/API:Imageinfo)
- [Réutilisation des images de Wikimedia Commons](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)

Sources consultées le 7 novembre 2026. Les preuves de licence propres aux images sont archivées séparément.
