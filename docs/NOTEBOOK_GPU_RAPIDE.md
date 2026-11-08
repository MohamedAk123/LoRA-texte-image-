# Notebook GPU rapide

Fichier : `output/jupyter-notebook/zellige_gpu_rapide.ipynb`.
Archive à importer : `dist/zellige-lora-gpu-rapide.zip` (version mise à jour).

Le notebook peut être ouvert dans la session Colab existante. Il met à jour les sources,
conserve les résultats et cherche les rangs 4/8 aux étapes 125/250 compatibles avec
la configuration et les empreintes du jeu de données. Si les quatre adaptateurs
sont complets, aucun nouvel entraînement n'est lancé. Sinon, seuls les rangs manquants
sont entraînés. Un rang partiel est archivé puis recommencé ; aucun état d'optimiseur
n'est repris. Une archive des adaptateurs est proposée avant la génération.

Le protocole couvre les 21 images légendées et leurs licences, le split 15/6, la résolution
512 × 512, un premier rang puis sa comparaison au second, deux durées, la base sans LoRA,
les coûts, le respect du texte et les signes de surapprentissage. Les notes humaines restent
nécessaires, notamment pour la géométrie des motifs et les copies suspectes.

## Réduction du calcul

- 500 mises à jour maximum au lieu de 750 ; zéro si les adaptateurs compatibles existent déjà.
- 40 images de validation au lieu de 312 : quatre prompts, deux graines, quatre adaptateurs et la base.
- 24 images de test : six légendes réservées, deux graines et deux modèles.
- 20 pas de diffusion au lieu de 30, identiques entre les configurations comparées.
- fp16, cache des distributions latentes et des textes, batch 2 et accumulation 2 pendant l'apprentissage.
- Pipeline de génération maintenu en CUDA, SDPA de PyTorch conservé, sans attention slicing ni offload CPU.
- Sauvegarde et progression par image, vérification des empreintes et reprise des conditions manquantes.
- Phase d'évaluation séparée pour ne pas relancer les générations quand seules les métriques manquent.

L'ancien parcours produisait 312 + 36 = 348 images à 30 pas ; le nouveau en produit
64 à 20 pas. Cela réduit de près de 88 % le nombre nominal de pas de diffusion
pour ces deux phases, sans garantir une réduction identique du temps total.
Le modèle, le calcul CLIP, les chargements et les interventions humaines ont aussi un coût.
La génération à une image par appel privilégie ici une reprise fiable et une faible mémoire.

L'étude est exploratoire : deux rangs, deux durées et deux graines de génération.
Elle ne mesure pas les longues durées ou la variabilité entre graines d'entraînement.
Les anciennes images générées à 30 pas restent séparées du nouveau protocole à 20 pas.

## Validation

Syntaxe des cellules, structure du notebook, budget expérimental, placement GPU simulé,
reprise idempotente et intégrité des images vérifiés localement. Le mécanisme LoRA est
testé sur un petit UNet CPU. L'exécution intégrale du nouveau notebook sur T4 reste à effectuer.
La cadence rapportée par l'utilisateur (environ 1,24 s par mise à jour) suggère environ
10 minutes de calcul pour 500 mises à jour, hors préparation ; aucun temps total n'est promis.

Source technique : [Diffusers — mémoire et placement GPU](https://huggingface.co/docs/diffusers/v0.35.1/en/optimization/memory).
