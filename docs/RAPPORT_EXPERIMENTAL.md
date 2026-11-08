# Rapport expérimental — à compléter après exécution GPU

## Question

Quel rang LoRA et quel nombre d'étapes offrent le meilleur compromis entre respect des prompts, qualité du zellige, coût et absence de mémorisation excessive ?

## Données

21 images Wikimedia, licences individuelles archivées, 15 train et 6 test. Résolution 512 × 512. Décrire ici toute modification ultérieure et reporter le hash du manifest utilisé.

## Environnement et pilote

- GPU et VRAM : non mesurés.
- Versions : à relever dans `experiment.json` après exécution.
- Pilote rang 4 / 250 étapes : non exécuté sur GPU.
- Constats visuels : à renseigner après comparaison des quatre images du pilote.

## Comparaison

Insérer les tableaux produits dans `outputs/evaluation/summary.csv` et `training_costs.csv`. Joindre les notes de `human_ratings.csv`. Les lignes doivent inclure le modèle de base.

Échelle humaine : 1 = échec net, 2 = faible, 3 = partiel, 4 = bon, 5 = très bon. Noter séparément le respect des couleurs/formes/cadrage, la régularité des motifs et la diversité entre graines. Pour la copie suspecte, examiner les planches `nearest_neighbors/` ; ne pas conclure sur le seul cosinus CLIP. Ne pas remplir des notes sans regarder les images.

## Configuration retenue avant le test

- Rang : à choisir sur validation.
- Étape : à choisir sur validation.
- Intensité : à choisir sur validation.
- Justification et compromis : à rédiger.
- Fichier `selection.json` : à enregistrer avant d'accéder aux résultats de test.

## Test final

Comparer le modèle de base et la configuration figée sur les six légendes de test. Rapporter les réussites et les échecs, notamment quand une image ressemble trop à un exemple d'entraînement.

## Conclusion et limites

Aucune conclusion de performance disponible avant exécution. Discuter la taille réduite du jeu, la seule graine d'entraînement, les limites de CLIP et la variabilité des notes humaines. Indiquer si davantage d'images distinctes ou plusieurs répétitions seraient nécessaires.
