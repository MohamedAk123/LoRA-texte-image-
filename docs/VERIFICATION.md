# Vérification de la première version — 7 novembre 2026

## Contrôles exécutés

- Jeu réel : **21 images**, dont **15 train et 6 test**, RGB 512 × 512. Empreintes des sources et des fichiers préparés vérifiées. Aucun groupe partagé entre les deux partitions. Aucun doublon détecté au seuil dHash retenu.
- Plan d'expériences exécuté sans entraînement : rangs 4, 8 et 16 ; checkpoints 250, 500 et 1 000.
- **10 tests réussis** : split déterministe, groupes indivisibles, licences/revues manquantes, nombre d'images, fichiers altérés, protection contre l'écrasement, doublons, chemins, scores appariés, paramètres invalides et mécanisme LoRA.
- Test ML réel sur un petit UNet aléatoire, sans téléchargement de modèle : une optimisation modifie les adaptateurs et laisse les poids gelés identiques ; sauvegarde/rechargement Safetensors ; sortie adaptée conservée ; intensité zéro équivalente à la désactivation.
- Construction de l'interface Gradio avec pipeline simulé : **13 composants, 1 événement**, sans serveur public ni génération. Ce contrôle ne valide pas encore l'inférence GPU.
- Notebook : **21 cellules**, dont **11 cellules Python** analysées syntaxiquement ; aucune sortie préremplie ni mesure fictive.
- Archive Colab construite, contrôle ZIP effectué, puis extraction dans un dossier temporaire et nouvelle vérification des 21 sources, du jeu préparé et de la présence du notebook.
- Syntaxe de tous les modules Python et absence d'erreurs d'espacement vérifiées.

Commande principale : `.venv/Scripts/python.exe -m unittest discover -s tests -v`.

## Environnement de vérification locale

Windows, Python 3.14.0, PyTorch 2.11.0 CPU, Diffusers 0.35.1, Transformers 4.56.2, PEFT 0.17.1, Accelerate 1.10.1, Pillow 12.2.0, NumPy 2.4.4, Gradio 6.12.0. Les bibliothèques ML supplémentaires ont été installées dans `.venv` ; aucun poids du modèle complet n'a été téléchargé.

## Ce qui n'a pas encore été exécuté

Le runtime local ne fournit pas de CUDA à PyTorch. Le pilote Stable Diffusion, la campagne GPU, la génération réelle, le calcul CLIP sur ces générations, les évaluations humaines et la démonstration avec un adaptateur entraîné restent à exécuter dans Colab. Le notebook n'a donc pas été exécuté de bout en bout dans un runtime Colab. Les tests CPU et la validation syntaxique ne remplacent pas cette validation GPU.

L'archive livre une première version exploitable pour cette étape ; elle ne contient aucun adaptateur entraîné ni conclusion sur une amélioration du zellige.

## Vérification du correctif de durée

Après réception des métriques du pilote T4 transmises par l'utilisateur, la campagne courte et l'affichage des journaux ont été ajoutés. **16 tests passent** : les dix tests précédents et six contrôles couvrant le budget de 750 mises à jour, le batch effectif conservé, la résolution SHA sans réseau, l'estimation de durée, les sorties/erreurs du processus, son interruption et la cellule compatible avec l'ancienne archive.

Le plan court a été exécuté en mode `--plan-only`, les onze cellules Python du notebook et tous les modules ont été analysés syntaxiquement, puis l'archive a été reconstruite avec contrôle d'intégrité. Le nouveau profil batch 2 / accumulation 2 n'a pas été chronométré localement, faute de CUDA. Les valeurs du pilote sont documentées dans `PILOTE_T4_ET_CAMPAGNE_COURTE.md` avec leur provenance.
