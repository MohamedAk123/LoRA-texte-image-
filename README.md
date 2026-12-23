# Zellige marocain avec LoRA

Projet 5 : spécialiser un modèle texte-image existant et comparer rangs, étapes, respect du texte, coût et surapprentissage.

**État du projet** — Les données sont préparées. Le pilote et les trois trajectoires de la campagne courte ont produit sept adaptateurs dans Colab. L’évaluation complète reste à terminer. Une sauvegarde de session permet de restaurer ces adaptateurs.

## Soutenance et démonstration

- [Zellige AI Studio — Du texte au zellige (PDF)](reports/Zellige%20AI%20Studio%20du%20texte%20au%20zellige.pdf)
- [Présentation PowerPoint](reports/Zellige_soutenance_9_diapos.pptx) · [Version PDF](reports/Zellige_soutenance_9_diapos.pdf) · [Mémo oral](reports/Zellige_memo_oral_9_diapos.pdf)
- [Rapport du projet](reports/rapport_zellige_ai_studio.pdf) · [Fiche de révision](reports/fiche_revision_soutenance_zellige.pdf)
- [Générateur Streamlit](app/Home.py) · [Notebook d’inférence](colab/zellige_gpu_inference.ipynb) · [Exemple généré](outputs/pinggy_connection_test.png)

Pour la démonstration avec les adaptateurs déjà entraînés, suivre la section [Interface Streamlit connectée à Google Colab](#interface-streamlit-connectée-à-google-colab). Les poids sont conservés sur Google Drive. Adapter `MODEL_DIR` dans le notebook au dossier contenant les six adaptateurs.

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

---



## Interface Streamlit connectée à Google Colab



### 1. Architecture



Zellige AI Studio utilise une architecture hybride qui sépare l'interface utilisateur de l'environnement d'inférence GPU.



```text

PC local Windows

&#x20;     |

&#x20;     v

Interface Streamlit (port 8501)

&#x20;     |

&#x20;     v

Pinggy (HTTPS)

&#x20;     |

&#x20;     v

Google Colab

&#x20;     |

&#x20;     v

API FastAPI (port 8000)

&#x20;     |

&#x20;     v

Stable Diffusion 1.5 + LoRA

&#x20;     |

&#x20;     v

GPU Tesla T4

```



L'interface Streamlit fonctionne localement sur Windows. Les requêtes de génération sont transmises à une API FastAPI exécutée dans Google Colab. Pinggy permet à l'interface locale d'accéder à cette API via une URL HTTPS temporaire.



### 2. Environnement Google Colab



Le notebook utilisé pour l'inférence est :



`colab/zellige_gpu_inference.ipynb`



Il assure les opérations suivantes :



1. Préparation de l'environnement d'inférence.

2. Montage de Google Drive.

3. Chargement du modèle Stable Diffusion 1.5.

4. Accès aux six adaptateurs LoRA sauvegardés dans Google Drive.

5. Initialisation de l'API FastAPI.

6. Démarrage du serveur Uvicorn sur le port 8000.

7. Création du tunnel Pinggy.



Les six checkpoints disponibles sont :



| Rang LoRA | Étape |

|---|---|

| Rank 4 | Step 0125 |

| Rank 4 | Step 0250 |

| Rank 8 | Step 0125 |

| Rank 8 | Step 0250 |

| Rank 16 | Step 0125 |

| Rank 16 | Step 0250 |



Dossier des adaptateurs dans Google Drive :



`Zellige_AI_Studio/rapid_20261117_141920`



### 3. API FastAPI



L'API expose deux endpoints principaux.



#### Vérification de disponibilité



`GET /health`



Permet de vérifier l'état du serveur, le modèle chargé, le GPU utilisé et le nombre de checkpoints disponibles.



#### Génération d'images



`POST /generate`



Cet endpoint reçoit les paramètres de génération et retourne les images générées au format PNG encodé en Base64.



**Paramètres de la requête :**



| Paramètre | Type | Valeur par défaut | Contraintes |

|---|---|---|---|

| prompt | String | Obligatoire | 1 à 2000 caractères |

| negative_prompt | String | Prompt négatif prédéfini | 2000 caractères maximum |

| checkpoint | String | Obligatoire | 6 checkpoints disponibles |

| strength | Float | 0.8 | 0 à 1.5 |

| steps | Integer | 30 | 10 à 60 |

| seed | Integer | 42 | 0 à 2147483647 |

| image_count | Integer | 1 | 1 à 4 |



Le paramètre `strength` contrôle le poids de l'adaptateur LoRA.



Paramètres internes de génération :



- Guidance scale : 7.5

- Résolution : 512 × 512 pixels

- Génération séquentielle des images sur le GPU.

- Incrémentation du seed pour chaque image supplémentaire.



**Sécurité :**



L'endpoint `/generate` utilise une authentification Bearer Token. Le token est généré dynamiquement au démarrage de l'API.



### 4. Configuration de l'interface Streamlit



L'interface locale utilise le fichier :



`.streamlit/secrets.toml`



Ce fichier contient l'URL du tunnel Pinggy et le token d'authentification.



Exemple de configuration :



```toml

API_URL = "https://votre-tunnel.free.pinggy.net"

API_TOKEN = "YOUR_API_TOKEN"

```



Remplacer les valeurs fictives par l'URL et le token de la session Colab active.



**Important :** le fichier `secrets.toml` contient des informations sensibles. Il est exclu du dépôt Git grâce au fichier `.gitignore`. Ne jamais publier son contenu.



### 5. Lancement de l'application



**Étape 1 — Démarrer Google Colab**



- Ouvrir `colab/zellige_gpu_inference.ipynb`.

- Connecter un environnement GPU.

- Exécuter les cellules dans l'ordre.

- Attendre le démarrage de FastAPI et du tunnel Pinggy.

- Récupérer l'URL du tunnel et le token généré.



**Étape 2 — Configurer Streamlit**



Mettre à jour `.streamlit/secrets.toml` avec l'URL et le token de la session active.



**Étape 3 — Démarrer l'interface locale**



Depuis la racine du projet :



```powershell

python -m pip install -e . streamlit
python -m streamlit run app/Home.py --server.address 127.0.0.1

```



L'interface est accessible à l'adresse :



`http://localhost:8501`



### 6. Gestion des sessions



Pinggy fournit une URL temporaire. Après un redémarrage de l'environnement Colab, il faut :



1. Relancer le notebook.

2. Recharger le modèle et les adaptateurs.

3. Redémarrer FastAPI et le tunnel Pinggy.

4. Récupérer la nouvelle URL et le nouveau token.

5. Mettre à jour `.streamlit/secrets.toml`.

6. Relancer ou actualiser l'interface Streamlit.



L'interface locale dépend donc de la disponibilité de la session Google Colab et de son GPU.



### 7. Technologies utilisées

- Python
- Streamlit
- FastAPI
- Uvicorn
- PyTorch
- Hugging Face Diffusers
- Stable Diffusion 1.5
- LoRA
- Google Colab
- Google Drive
- Pinggy
- Pillow
