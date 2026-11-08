# Pilote T4 et campagne courte

## Résultats communiqués par l'utilisateur

Source : message de l'utilisateur dans cette conversation, le 7 novembre 2026. Les métriques et poids originaux n'ont pas été rapatriés depuis Colab.

| Mesure | Valeur transmise |
|---|---:|
| GPU | Tesla T4 |
| Rang / mises à jour | 4 / 250 |
| Perte finale | 0,07880092738196254 |
| Durée totale | 468,282175 s |
| Préparation | 71,767494 s |
| Boucle d'entraînement | 396,514393 s |
| Mémoire maximale allouée | 1,904391 Gio |
| Mémoire maximale réservée | 2,003906 Gio |
| Paramètres entraînables | 797 184 |
| Adaptateur | 3 226 184 octets |
| Présentations d'images | 1 000 |
| Mises à jour ignorées | 0 |

Le GPU à 0 % dans le diagnostic suivant a été observé après l'arrêt de la cellule, confirmé par l'utilisateur. Cette observation n'établit aucun dysfonctionnement CUDA.

## Réduction du budget expérimental

Grille longue : 3 trajectoires × 1 000 mises à jour = 3 000 mises à jour. Les checkpoints 250 et 500 ne sont pas des entraînements séparés.

Grille courte : 3 trajectoires × 250 mises à jour = 750 mises à jour, avec sauvegardes à 125 et 250. Réduction de **75 % du nombre de mises à jour**, sans promesse de réduction exactement proportionnelle du temps total.

À la cadence observée de 396,514393 / 250 ≈ 1,586 s par mise à jour :

- grille longue : environ 79,3 minutes de calcul, hors préparation ;
- grille courte : environ 19,8 minutes de calcul, hors préparation.

Le batch physique passe de 1 à 2 et l'accumulation de 4 à 2 ; les quatre présentations par mise à jour sont conservées. Le profil court doit être chronométré séparément. Le gradient checkpointing et le fp16 sont conservés. La précision de la comparaison doit être discutée avec seulement deux durées d'entraînement et une seule graine d'apprentissage.

## Correctifs livrés

- Profil `configs/experiment_fast.json` et cellule autonome compatible avec l'ancienne archive.
- Sorties stdout/stderr relayées en direct ; mode Python `-u` ; arrêt du processus enfant sur interruption.
- Messages de phase et temps restant estimé par rang dans le script mis à jour.
- Résolution directe d'une révision SHA déjà fixée.
- Notebook ajusté au parcours court et variable `STUDY` conservée pour les cellules suivantes.

Les tests logiciels ne constituent pas un benchmark T4 du nouveau profil. Le gain de débit, la mémoire supplémentaire et la qualité des images restent à mesurer dans Colab.
