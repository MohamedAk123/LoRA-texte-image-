# Zellige marocain avec LoRA

Projet 5 : spécialiser un modèle texte-image existant et comparer rangs, étapes, respect du texte, coût et surapprentissage.

**État du projet** — Les données sont préparées. Le pilote et les trois trajectoires de la campagne courte ont produit sept adaptateurs dans Colab. L’évaluation complète reste à terminer. Une sauvegarde de session permet de restaurer ces adaptateurs.

## Commencer dans Google Colab

Depuis un clone du dépôt, construire l’archive du projet à partir des données et du code versionnés.

```bash
python -m pip install -e .
python -m scripts.package_colab
```

1. Ouvrir [Google Colab](https://colab.research.google.com/) et importer le [notebook GPU rapide](output/jupyter-notebook/zellige_gpu_rapide.ipynb).
2. Choisir **Exécution → Modifier le type d'exécution → GPU**.
3. Exécuter la cellule d'import et sélectionner `dist/zellige-lora-colab.zip`.
4. Suivre les cellules d’installation, de vérification, de comparaison et de test final. Le parcours rapide compare quatre adaptateurs sur 40 images de validation et réutilise les adaptateurs compatibles déjà présents.

Pour VS Code, utiliser le [notebook adapté à l’extension Colab](output/jupyter-notebook/zellige_gpu_rapide_vscode.ipynb). Nommer une copie de l’archive `zellige-lora-gpu-rapide.zip` et la téléverser dans `/content` avec **Upload to Colab**. Le notebook indique comment restaurer et télécharger les sauvegardes.

Le [notebook de la campagne courte](output/jupyter-notebook/zellige_lora_colab.ipynb) utilise trois rangs et deux checkpoints, soit 750 mises à jour. La grille longue reste disponible dans `configs/experiment.json`. Le pilote communiqué sur Tesla T4 a pris 468,3 s au total, dont 396,5 s d’entraînement. Aucun tarif GPU n’a été renseigné.

## Réduire la durée dans une session Colab déjà ouverte

Remplacer la cellule `STUDY = ...; run(...)` par le contenu de [scripts/colab_fast_cell.py](scripts/colab_fast_cell.py). Cette cellule fonctionne aussi avec la première archive : elle crée une configuration distincte, conserve la variable `STUDY` utilisée ensuite et affiche les sorties en direct. Les anciennes expériences sont conservées.

Le profil court utilise les rangs **4/8/16**, les checkpoints **125/250**, un batch de **2** et une accumulation de **2**. Le batch effectif reste 4. Il réduit le total de 3 000 à **750 mises à jour** et couvre toujours plusieurs rangs et plusieurs durées. Il ne permet pas de conclure sur les entraînements à 500 ou 1 000 étapes. L'estimation de 20 minutes de calcul, hors préparation, est une extrapolation du pilote ; ce nouveau profil n'a pas encore été chronométré sur T4.

Pour un projet à jour, la commande équivalente est :

```bash
python -u -m zellige_lora.train --config configs/experiment_fast.json --out runs/study_fast
```

Les checkpoints sont `step-0125` et `step-0250`. L'évaluation automatique découvre ces six adaptateurs ; à paramètres de génération constants, elle produit 312 images, contre 456 pour la grille longue.

## Ce qui est fourni

- **21 images** avec attribution, licence, source et légende ; **15 train + 6 test**, RGB 512 × 512.
- Collecte Wikimedia et historique des exclusions ; groupes de motifs et vérification des doublons.
- LoRA du UNet uniquement, modèle de base et versions principales fixés.
- Comparaison proposée : **rangs 4/8/16 × étapes 250/500/1 000**.
- Génération appariée, mesures CLIP, coût GPU, inspection des voisins du train et grille humaine.
- Démonstration Gradio : prompt, intensité et avant/après à graine identique.

Lire [l'analyse complète du cahier des charges](docs/ANALYSE_CAHIER_DES_CHARGES.md), [les attributions](data/ATTRIBUTION.md) et [le modèle de rapport](docs/RAPPORT_EXPERIMENTAL.md).

## Commandes locales et GPU

Depuis la racine du projet, dans un environnement Python 3.11 ou ultérieur :

```bash
python -m pip install -e .
python -m zellige_lora.data verify
python -m zellige_lora.train --plan-only
python -m unittest discover -s tests -v
```

Pour les opérations ML, utiliser l'environnement GPU Colab et installer `python -m pip install -e ".[ml]"`. Les tests ML facultatifs sont ignorés si leurs dépendances manquent.

```bash
# Premier entraînement simple, distinct de la campagne.
python -m zellige_lora.train --out runs/pilot --ranks 4 --checkpoints 250
python -m zellige_lora.inference --study runs/pilot --adapter runs/pilot/rank-4/step-0250 --prompts configs/smoke_prompts.json --seeds 123 --scales 1.0 --out outputs/pilot

# Trois trajectoires et neuf checkpoints.
python -m zellige_lora.train --out runs/study
python -m zellige_lora.inference --study runs/study --all-checkpoints --out outputs/validation
python -m zellige_lora.evaluate --generation outputs/validation --out outputs/evaluation
```

Après choix du meilleur compromis sur la validation, sélectionner **un** checkpoint et **une** intensité pour le test final. Le notebook exige cette sélection explicitement. Exemple de syntaxe uniquement :

```bash
python -m zellige_lora.inference --study runs/study --adapter runs/study/rank-8/step-0500 --phase test --scales 1.0 --out outputs/final_test
python -m zellige_lora.evaluate --generation outputs/final_test --out outputs/final_evaluation
python -m zellige_lora.demo --study runs/study --adapter runs/study/rank-8/step-0500
```

L'exemple `rank-8/step-0500` n'est pas une recommandation fondée sur des résultats. Les dossiers existants ne sont pas écrasés : utiliser un nouvel `--out` pour relancer une expérience. Les adaptateurs sont conservés à chaque checkpoint ; cette version ne reprend pas l'état de l'optimiseur après une interruption.

## Organisation

| Chemin | Rôle |
|---|---|
| `configs/` | Modèle, grille d'expériences et prompts fixés |
| `data/manifest.jsonl` | Sélection et légendes examinées |
| `data/license_evidence.json` | Métadonnées Wikimedia archivées |
| `data/processed/` | Images 512 × 512, train/test et empreintes |
| `zellige_lora/` | Préparation, entraînement, inférence, évaluation et démo |
| `tests/` | Tests CPU, intégrité et mécanisme LoRA |
| `runs/` | Adaptateurs et coûts produits par les entraînements |
| `outputs/` | Générations, tableaux et voisins visuels |
| `output/jupyter-notebook/` | Notebook Colab |

Les 21 originaux sélectionnés et les versions préparées sont versionnés pour rendre le projet reproductible. Les autres téléchargements, poids et résultats de session sont ignorés par Git. Les photographies restent sous leurs licences individuelles. Conserver leurs attributions lors du partage.

## Reconstituer la préparation

L'archive inclut les originaux sélectionnés et le manifest. Pour refaire la préparation sans écraser la version validée :

```bash
python -m zellige_lora.data prepare --output data/processed_v2
```

Pour une collecte supplémentaire : `python -m zellige_lora.commons --limit 60`. Les nouveaux fichiers restent des **candidats non validés** ; ils ne sont jamais ajoutés automatiquement au jeu d'entraînement.
