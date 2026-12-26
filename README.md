# TrustVision

Classification de défauts de surface sur des tôles d'acier, avec un accent sur la confiance qu'on peut accorder au modèle : calibration, explications, robustesse, apprentissage continu et rejet des images hors distribution.

Projet intégrateur, module **IA Avancée**, ENSA Fès, Pr. Oussama El Gannour.

**Données :** NEU-CLS, 1 800 images, 6 classes. Découpage fixe : 1 260 images d'entraînement, 180 de calibration, 360 de test (`configs/splits.json`).

## Lancer le projet

### Sur Google Colab

1. Ouvrir [`notebooks/TrustVision_Colab.ipynb`](notebooks/TrustVision_Colab.ipynb) dans Colab et choisir un GPU T4.
2. Cliquer sur *Exécution > Tout exécuter*.

Le notebook contient tout le code. Il télécharge les données et les modèles, sauvegarde l'existant, réentraîne S1 et S4, recalcule les résultats, lance les tests et exporte une archive. Les options `RETRAIN_*` (cellule 0.5) permettent de réentraîner aussi les autres étapes.

Une exécution du 28 décembre 2026, avec toutes ses sorties, est dans [`notebooks/TrustVision_Execution_2026-12-28.ipynb`](notebooks/TrustVision_Execution_2026-12-28.ipynb).

### En local

```bash
git clone https://github.com/yassine-cmd/TrustVision.git
cd TrustVision
python -m venv .venv
.\.venv\Scripts\activate          # Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt

python -m src.gradio_app           # démonstrateur : http://localhost:7860
pytest                             # tests
```

Les modèles entraînés sont dans `checkpoints/`. Les images NEU-CLS (27 Mo) sont téléchargées au premier lancement.

## Résultats

Mesures sur les 360 images de test, graine 42. Source : [`results/cross_effects_table.json`](results/cross_effects_table.json) et `results/s4_ewc.json`.

| Étape | Modèle | Exactitude | Macro-F1 | ECE | Exactitude sous FGSM (ε = 0,03) | Oubli |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S0 | CLIP + sonde linéaire | 99,44 % | 0,9945 | 0,0056 | 21,11 % | — |
| S1 | SimCLR + sonde linéaire | 99,17 % | 0,9917 | 0,0068 | 9,72 % | — |
| S2 | CNN | 98,06 % | 0,9806 | 0,0121 | 21,39 % | — |
| S3 | CNN entraîné contre les attaques | 93,89 % | 0,9389 | 0,0307 | 76,11 % | — |
| S4 | Rejeu seul (40 images par ancienne classe) | 95,28 % | 0,9532 | 0,0238 | 6,39 % | 5,00 % |
| S4 | EWC + rejeu | 93,89 % | 0,9392 | 0,0285 | 7,78 % | 5,00 % |
| S4 | Sans protection | 49,72 % | 0,3397 | 0,1857 | 5,56 % | 100,00 % |

L'ECE mesure l'écart entre la confiance annoncée et l'exactitude réelle (0 = parfait). Elle est donnée après *temperature scaling*, sauf si celui-ci n'améliorait pas la calibration. L'attaque FGSM vise le modèle brut, sauf pour S0 (sonde calibrée).

### Ce qu'on peut en conclure

- **CLIP (S0)** est le plus précis avec une simple sonde linéaire, mais ne sait pas nommer les défauts à partir de phrases (25,56 %) et il est bien plus lent que notre CNN. Il sert donc de deuxième avis : quand le CNN hésite, CLIP aide l'opérateur (52 bonnes réponses sur 54 images douteuses, contre 47 pour le CNN).
- **SimCLR (S1)** aide quand les étiquettes sont très rares. Avec 12 images étiquetées : 82,2 %, contre 72,6 % pour un CNN entraîné assez longtemps (200 pas, moyenne sur 3 découpages). Avec 60 images, l'écart n'est plus démontré.
- **Le CNN (S2)** est précis et bien calibré. Aucune de ses 7 erreurs n'est triée automatiquement par la ligne simulée, qui traite seule 84,4 % des images. Le seuil (97 %) est réglé sur les images de calibration par `scripts/calibrate_line_threshold.py`.
- **La défense (S3)** fait passer l'exactitude sous FGSM de 21,4 % à 76,1 %, au prix de 4,2 points sur les images normales. Face à une attaque plus forte (PGD-10), il ne reste que 30 %.
- **Pour apprendre 3 classes de plus (S4)**, garder 40 images par ancienne classe suffit. EWC seul oublie presque tout, et n'apporte rien de plus au rejeu.

### Limites

- NEU-CLS est petit, pris sous un éclairage régulier, et ne contient aucune tôle sans défaut.
- S4 n'est mesuré que sur une graine, et les comparaisons de S1 sur trois : les écarts de quelques points sont à prendre avec prudence.
- Le filtre arrête le bruit, mais pas les changements discrets : 64,7 % des images tournées de 90°, 53,3 % des images trop claires et 82,5 % des images gris uni sont encore triées automatiquement.
- La ressemblance entre les cartes Grad-CAM et l'attention de CLIP (0,8019) ne prouve rien : une carte uniforme obtient 0,9296.

## Démonstrateur

L'application Gradio contient une vue d'ensemble et cinq onglets :

1. **CLIP et attention (S0)** : classification par phrases et cartes d'attention, avec choix de la couche et de la tête.
2. **SimCLR (S1)** : effet du nombre d'étiquettes.
3. **Confiance et attaque (S2/S3)** : CNN standard et CNN défendu côte à côte, avec attaque FGSM, explications et rejet hors distribution.
4. **Apprentissage continu (S4)** : comparaison des stratégies contre l'oubli.
5. **Ligne de tri 3D (bonus)** : simulation où chaque tôle est classée par le modèle S2. Si la confiance est trop faible ou l'image inhabituelle, la ligne s'arrête et l'opérateur décide. Quand le CNN hésite, CLIP lui donne un deuxième avis.

## Audit de robustesse (Q3)

Cette étude compare le CNN standard (S2) au CNN entraîné avec des images attaquées (S3) sur trois découpages des données. Résultats complets dans `results/q3/`.

| Moyenne sur 3 découpages | S2 standard | S3 défendu |
| :--- | :---: | :---: |
| Images normales | 99,07 % | 94,72 % |
| FGSM (ε = 0,03) | 14,82 % | 70,46 % |
| PGD-10 (ε = 0,03) | 0,00 % | 33,06 % |
| Bruit aléatoire de même amplitude | 44,08 % | 93,06 % |

La défense protège bien contre FGSM et le bruit, mais seulement en partie contre PGD.

```bash
python scripts/run_q3_audit.py --stage all
python scripts/run_q3_revision.py --stage all
python scripts/make_q3_figures.py
```

## Organisation

```text
src/            code des modèles, de l'évaluation et de l'application
scripts/        expériences complémentaires, figures, génération du notebook Colab
tests/          tests automatisés
notebooks/      notebook Colab, notebook maître et notebooks par piste (A, B, C)
configs/        découpage des données
checkpoints/    modèles entraînés
results/        mesures (JSON) et figures
factory_line/   simulation 3D de la ligne de tri
```

Le notebook Colab est généré à partir du code local. Après une modification du code : `python -m scripts.build_colab_notebook`.
