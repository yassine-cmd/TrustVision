# TrustVision

Pipeline industriel d'inspection de qualité d'acier sur le jeu de données **NEU-CLS** (1 800 images, 6 classes de défauts).  
Projet intégrateur · Module **IA Avancée** · ENSA Fès · Pr. Oussama El Gannour.

---

## 🚀 Démarrage Rapide (En 3 Minutes)

### Option 1 : Google Colab (Recommandé pour l'évaluation)
1. Ouvrir [`notebooks/TrustVision_Master.ipynb`](notebooks/TrustVision_Master.ipynb) dans [Google Colab](https://colab.research.google.com).
2. Choisir le runtime : **CPU** suffit pour l'audit et la démo (passer en **GPU T4** uniquement pour ré-entraîner de zéro).
3. Exécuter les cellules dans l'ordre :
   * **Cellule 1** : Téléchargement du projet et vérification SHA-256 du découpage des données.
   * **Cellule 2** : Lancement de la suite de tests (`!pytest -v`). **127 tests validés**.
   * **Cellule 3** : Affichage de la matrice d'effets croisés et lancement du démonstrateur interactif Gradio (5 onglets).

### Option 2 : Exécution Locale (Terminal)
```bash
# 1. Cloner le projet et entrer dans le dossier
git clone https://github.com/yassine-cmd/TrustVision.git
cd TrustVision

# 2. Créer et activer l'environnement virtuel
python -m venv .venv
# Sur Windows :
.\.venv\Scripts\activate
# Sur Linux/Mac :
source .venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer les 127 tests de régression (quelques minutes sur CPU)
pytest -v

# 5. Lancer l'interface interactive Gradio
python -m src.gradio_app
```
L'interface s'ouvre directement à l'adresse : `http://localhost:7860`.

---

## 📊 Matrice d'Effets Croisés & Métriques Obtenues

Toutes les métriques ci-dessous sont issues du fichier consolidé [`results/cross_effects_table.json`](results/cross_effects_table.json) et vérifiées par tests automatiques :

| Étape | Modèle / Approche | Acc Clean | Macro-F1 | ECE (Calibré) | Rob Acc ($\varepsilon=0.03$) | XAI Sim (vs ViT) | Stabilité Intra-XAI | Forgetting | Latence CPU (mesurée) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0** | **CLIP Linear Probe** (Réf.) | **99.44%** | 0.9945 | **0.0056** | 21.11% | — *(Réf.)* | — | — | 153.7 ms |
| **S1** | **SimCLR Linear Probe** (100%) | 97.22% | 0.9722 | 0.0087 | 15.00% | 0.7118 | — | — | 6.3 ms |
| **S2** | **Baseline CNN** ($T=0.9276$) | 98.06% | 0.9806 | 0.0121 | 21.11%† | 0.7663 | — | — | 6.3 ms (13.4 ms + OOD) |
| **S3** | **CNN Défense Adversariale** | 93.89% | 0.9389 | 0.0307 | **76.11%** | — | **0.9090** | — | 6.3 ms |
| **S4** | **Replay Seul** (Tampon 40/classe) | **93.06%** | 0.9306 | 0.0266‡ | 7.22% | — | — | **6.67%** | 6.3 ms |
| **S4** | **EWC + Replay** ($\lambda=10$) | 86.39% | 0.8633 | 0.0765* | 15.00% | 0.7961 | 0.9831 | 7.22% | 6.3 ms |

*\*Note S4 : Pour EWC + Replay, la calibration a divergé (plancher $T=0.001$), déclenchant la règle de sécurité « No-Harm » qui conserve les probabilités brutes non recalibrées.*  
*†Note S2 : `21.11%` (76/360) correspond au wrapper calibré `ModelWithTemperature(T=0.9276)` dans `cross_effects_table.json` ; sur les logits bruts (`s3_adversarial.json`), la robustesse FGSM à $\varepsilon=0.03$ est de `21.39%` (77/360).*  
*‡Note S4 Replay : Dans `results/s4_ewc.json`, l'ECE calibré de Replay seul est `0.0266` ($T=0.6685$, ECE brut `0.0495`) ; `xai_sim` et `intra_xai_stab` sont non évalués (`null`).*

### Ce qu'il faut retenir de ces résultats :
1. **Plafond de performance (S0)** : CLIP atteint 99.44% et sert d'oracle de référence pour la localisation spatiale d'attention (`clip_attn_test.npy`).
2. **Peu d'étiquettes (S1)** : à **1% d'étiquettes** (moyenne sur les seeds `[42, 123, 999]`), SimCLR atteint **73.24%** contre **25.28%** pour le CNN entraîné de zéro avec le même nombre d'époques ; à **5%**, **88.06%** contre **33.89%**. Cet écart vient surtout du budget d'entraînement : avec si peu d'images, le CNN de zéro ne fait que quelques pas de gradient. Avec 200 pas, il atteint **73.70%** à 1% et **91.85%** à 5%, donc SimCLR n'apporte pas de gain mesurable ici (`scripts/check_scratch_baseline.py`, `results/s1_scratch_check.json`). Une sonde sur CLIP figé fait mieux : **86.11%** à 1% et **97.59%** à 5% (`scripts/check_clip_few_labels.py`, `results/s0_clip_few_labels.json`).
3. **Audit de confiance & explicabilité (S2)** : Le Temperature Scaling ($T=0.9276$) réduit l'ECE de **0.0129** à **0.0121** (IC 95% `[0.0079 ; 0.0263]`) et la NLL de `0.0590` à `0.0566`. Grad-CAM s'aligne avec l'attention de CLIP à **0.7663** de similarité cosinus (`0.7843` vs Integrated Gradients).
4. **Défense robuste & stabilité XAI (S3)** : Sous attaque FGSM ($\varepsilon=0.03$), l'entraînement robuste fait passer l'exactitude de 21.11% à **76.11%**. Les explications visuelles restent stables à **0.9090** (stabilité intra-pipeline).
5. **Apprentissage continu honnête (S4)** : En extension de classes sans identifiant de tâche (3 $\to$ 6 classes), le **Replay seul domine l'hybride EWC + Replay** (93.06% vs 86.39%). La pénalité EWC sur-contraint le petit réseau, un résultat scientifique négatif documenté en toute transparence.
6. **Sécurité industrielle OOD** : Détection des anomalies hors-distribution (Mahalanobis + Énergie libre) avec une latence CPU mesurée de **13.37 ms** (`6.32 ms` CNN seul), largement sous la contrainte automate (PLC) de 30 ms.

---

## 🎛️ Démonstrateur Gradio

```bash
python -m src.gradio_app   # puis ouvrir http://localhost:7860
```

Tous les modèles sont chargés au démarrage. Les résultats se mettent à jour dès qu'on change une image ou un réglage. Les six images d'exemple viennent du jeu de test.

* **Vue d'ensemble** : les chiffres clés des étapes S0 à S4, avec un bouton vers chaque démonstration, et le tableau comparatif des modèles.
* **01 · CLIP et attention (S0)** : cinq phrases au choix ou une phrase libre, l'exactitude mesurée pour chacune des cinq et la carte d'attention moyenne des 12 couches.
* **02 · SimCLR (S1)** : courbes selon la part d'étiquettes, avec le contrôle à 200 pas, et essai de chaque modèle sur une image.
* **03 · Confiance et attaque (S2/S3)** : le CNN standard et le CNN défendu côte à côte sur la même image, avec la température $T$, la force $\varepsilon$ de l'attaque FGSM, Grad-CAM, Integrated Gradients et la décision (tri automatique ou opérateur).
* **04 · Apprentissage continu (S4)** : sans protection, EWC (λ de 0.1 à 100), EWC + rejeu, rejeu seul.
* **05 · Ligne de tri 3D (bonus)** : ouvre `/factory-line`, une simulation Three.js où chaque tôle est classée par le modèle S2 via `/predict`. Une tôle est triée automatiquement si la confiance atteint $\tau_{95} = 0.9940$ et si le filtre OOD l'accepte ; sinon la ligne s'arrête et l'opérateur décide.

---

## 🛡️ Reproductibilité & Tests Automatisés

Le dépôt est protégé par une suite de **127 tests automatisés** qui tournent en quelques minutes sur CPU :

```bash
pytest -v
```

### Répartition des 127 tests :
* **`tests/test_colab_e2e.py` (7 tests)** : Vérifie la syntaxe AST des 4 notebooks, l'absence de chemins absolus en dur, et la présence de tous les checkpoints et fichiers de résultats.
* **`tests/test_gradio_e2e.py` (23 tests)** : Valide la vue d'ensemble, les 5 onglets, les réglages et le graphe d'événements Gradio sans lancer de serveur web.
* **`tests/test_exp_a.py` (16 tests)** : Vérifie l'algèbre des têtes d'attention $QKV$, l'extraction ViT et le hachage SHA-256 du split.
* **`tests/test_exp_b.py` (15 tests)** : Vérifie les contrats CNN, les bornes de bruit FGSM $[0, 1]$, la préservation du classement après calibration et Grad-CAM.
* **`tests/test_exp_c.py` (22 tests)** : Vérifie la perte NT-Xent SimCLR, l'extension de tête 3 $\to$ 6 classes, la matrice de Fisher et le garde-fou « No-Harm » de calibration.
* **`tests/test_ood.py` (13 tests)** : Vérifie l'interception des NaN/Inf, la détection Mahalanobis/Énergie et le respect de la latence industrielle (< 30 ms).
* **`tests/test_factory_api.py` (11 tests)** : Vérifie `/predict` et les règles de tri de la ligne 3D (éjection, contrôle opérateur, entrées invalides), et que le bouton de l'onglet 5 ouvre la ligne au lieu de la télécharger.
* **`tests/test_q3_artifacts.py` (20 tests)** : Garde-fous numériques du mini-article Q3 (sens des effets, tests appariés, effondrement des prédictions, contrôles négatifs calibration et Grad-CAM, bornes PGD/bruit, attaques fortes, corruptions, mécanisme, BatchNorm, variantes 3 partitions, augmentation, transfert, balayage fréquentiel, budget élargi et calibration signée).

### Garanties de Reproductibilité :
1. **Découpage cryptographié** : `configs/splits.json` verrouille le split 70/10/20 avec son empreinte SHA-256 : `2848c9ae7cb7c2ef4197ce18e5dd4352d28430724b46953d27b61340921a510c`.
2. **Graines figées** : Seeds fixées à `[42, 123, 999]` avec `torch.backends.cudnn.deterministic = True`.
3. **Checkpoints inclus** : tous les modèles entraînés (~64 Mo au total) sont dans `checkpoints/`. Seul le jeu NEU-CLS (~27 Mo) est téléchargé au premier accès ; ensuite tout tourne hors ligne.

---

## 📁 Structure du Projet

```text
TrustVision/
├── checkpoints/             # Poids pré-entraînés inclus (.pt)
│   ├── cnn_base_seed42.pt   # Modèle de base S2
│   ├── cnn_adv_seed42.pt    # Modèle robuste S3
│   ├── ood_base_seed42.pt   # Détecteur Mahalanobis S2/S3
│   ├── ood_adv_seed42.pt    # Détecteur Mahalanobis S3
│   └── ewc_*.pt             # Checkpoints d'apprentissage continu S4
├── configs/
│   └── splits.json          # Découpage strict 70/10/20 (seeds 42, 123, 999)
├── data/
│   └── NEU-CLS/             # Jeu de données officiel (6 classes x 300 images)
├── factory_line/            # Jumeau numérique 3D WebGL (Three.js)
│   ├── index.html           # Scène 3D PBR (convoyeur, poste optique, trois baies de tri)
│   └── industrial-machine-vision-scene/ # Code source et assets de la scène 3D
├── notebooks/
│   ├── TrustVision_Master.ipynb  # Notebook maître d'évaluation et démo Colab
│   ├── exp_A.ipynb               # Travaux S0 (CLIP, Attention)
│   ├── exp_B.ipynb               # Travaux S2 & S3 (Confiance & Robustesse)
│   └── exp_C.ipynb               # Travaux S1 & S4 (SimCLR & EWC)
├── results/
│   ├── cross_effects_table.json  # Matrice d'effets croisés officielle S0-S4
│   ├── clip_attn_test.npy        # Cartes d'attention ViT pré-calculées
│   ├── figures/                  # Graphiques et diagrammes de fiabilité
│   └── q3/                       # Artefacts JSON de l'audit Q3
├── scripts/
│   ├── run_q3_audit.py      # Audit Q3 de base (PGD, bruit, variantes)
│   ├── run_q3_revision.py   # Attaques fortes, transfert, fréquence, calibration signée, XAI, BatchNorm
│   ├── make_q3_figures.py   # Figures du mini-article
│   ├── check_scratch_baseline.py  # Contrôle S1 : CNN de zéro sur 200 pas
│   ├── check_clip_few_labels.py   # CLIP contre SimCLR à 1% et 5% d'étiquettes
│   ├── check_report_controls.py   # Contrôles Grad-CAM, calibration S4 et filtre OOD
│   └── plot_report_figures.py     # Figures du rapport
├── docs/                    # Documents locaux (article, guides), non versionnés
├── src/
│   ├── clip_attn.py         # Implémentation CLIP & calcul QKV
│   ├── data.py              # DataLoaders normalisés [0, 1]
│   ├── eval.py              # Évaluation unifiée evaluate_all()
│   ├── ewc.py               # Algorithmes EWC et replay
│   ├── factory_api.py       # Route /predict et règles de tri de la ligne 3D
│   ├── gradio_app.py        # Application Gradio (vue d'ensemble et 5 onglets)
│   ├── model.py             # Architecture standard TrustVisionCNN
│   ├── ood.py               # Pipeline de sécurité industrielle Mahalanobis/Énergie
│   ├── simclr.py            # Pré-entraînement contrastif SimCLR
│   └── xai_cal_adv.py       # Grad-CAM, Integrated Gradients & FGSM
└── tests/                   # 127 tests automatisés (pytest)
    ├── conftest.py          # Fixtures partagées
    ├── test_colab_e2e.py    # Tests Colab et intégrité des artefacts
    ├── test_gradio_e2e.py   # Tests E2E des 5 onglets de l'interface
    ├── test_exp_a.py        # Tests piste A (S0)
    ├── test_exp_b.py        # Tests piste B (S2/S3)
    ├── test_exp_c.py        # Tests piste C (S1/S4)
    ├── test_ood.py          # Tests piste Sécurité Industrielle OOD
    ├── test_factory_api.py  # Tests de la route /predict et du tri de la ligne 3D
    └── test_q3_artifacts.py # Garde-fous numériques de l'audit Q3
```

## 🔬 Audit Q3 — Robustesse adversariale, calibration et effondrement des prédictions

Étude contrôlée S2 (entraînement standard) contre S3 (entraînement adversarial FGSM,
ε = 0,03) sur les trois partitions verrouillées de NEU-CLS. Une seule variable est
manipulée : la présence du branchement adversarial dans la fonction de perte.
La défense est évaluée sous FGSM, PGD-10/20, trois départs aléatoires, budget
élargi (ε = 0,10), transfert S2 ↔ S3, bruit de signe, balayage fréquentiel à
RMS égal et huit corruptions naturelles. Trois variantes d'entraînement
(ε = 0,01, mélange 100 %, entraînement au bruit) et une baseline d'augmentation
ordinaire isolent les facteurs de la recette ; le mécanisme du puits de
prédictions, la calibration signée et Grad-CAM sous attaque sont testés
séparément.

```bash
python scripts/run_q3_audit.py --stage all       # audit de base, PGD/bruit, variantes
python scripts/run_q3_revision.py --stage all    # attaques fortes, corruptions, transfert, fréquence, budget élargi, calibration signée, XAI, BatchNorm, variantes 3 splits, augmentation
python scripts/make_q3_figures.py                # figures du mini-article
# stages ciblés : attacks, corruptions, mechanism, xai_attack, bn, variants_multi, aug, transfer, freq_sweep, pgd010, signed_calib
```

**Reproduction.** Depuis la racine du dépôt, après `pip install -r requirements.txt` :
le jeu NEU-CLS est téléchargé automatiquement au premier accès (~27 Mo) ; les
checkpoints et les 20 JSON de `results/q3/` sont versionnés, donc l'audit et les
figures se régénèrent sans réentraînement. Chaque stage écrit son propre JSON et
peut être relancé seul. `pytest -q tests/test_q3_artifacts.py` vérifie les valeurs
citées dans l'article ; `pytest -q` couvre les 127 tests du projet. Le rapport et
le mini-article sont conservés localement et ne sont pas publiés sur GitHub.

| Métrique (moyenne sur 3 partitions) | S2 standard | S3 FGSM-AT | Δ |
|---|---|---|---|
| Précision propre | 99,07 ± 0,89 % | 94,72 ± 0,84 % | −4,35 pts |
| Précision robuste FGSM (ε = 0,03) | 14,82 ± 5,69 % | 70,46 ± 4,99 % | **+55,65 pts** |
| Précision robuste PGD-10 (ε = 0,03) | 0,00 % | 33,06 ± 2,82 % | +33,06 pts |
| Précision robuste PGD-20 (ε = 0,03) | 0,00 % | 28,52 % | +28,52 pts |
| Précision robuste PGD-10 (ε = 0,05) | 0,00 % | 13,06 % | +13,06 pts |
| Précision robuste PGD-10 (ε = 0,10) | 0,00 % | 3,52 % | +3,52 pts |
| PGD-10, pire cas sur 3 départs | 0,00 % | 32,78 % | +32,78 pts |
| Transfert S2 → S3 (PGD-10) | — | 90,37 % | — |
| Transfert S3 → S2 (PGD-10) | 27,31 % | — | — |
| Balayage fréquentiel S2 (passe-bas → passe-haut) | 79,8 → 42,1 % | 95,0 → 92,8 % | — |
| Précision sous bruit ±ε | 44,08 ± 1,25 % | 93,06 ± 2,20 % | +48,98 pts |
| ECE propre, calibré | 0,012 ± 0,003 | 0,024 ± 0,010 | +0,012 |
| ECE sous FGSM | 0,727 ± 0,054 | 0,068 ± 0,012 | −0,659 |
| ECE sous PGD-10 | 0,998 | 0,446 | −0,552 |

Les écarts signés confiance moins précision (moyenne sur trois partitions) valent
−1,6 et −5,4 points en propre, +72,7 et +1,8 sous FGSM, +99,8 et +44,6 sous
PGD-10 : S3 est sous-confiant en propre et redevient surconfiant sous PGD.

Sous FGSM, S2 concentre 54 à 73 % de ses prédictions sur `crazing` et n'attribue
jamais la classe `inclusion` ; sa matrice de confusion montre que le rappel de
`crazing` n'est élevé que sur une partition (0,87, puis 0,07 et 0,17). S3 garde
une distribution équilibrée, mais sous PGD son rappel est nul sur `inclusion` et
`rolled-in_scale` malgré un histogramme plat. Le puits de S2 est reproduit par un
bruit gaussien de même amplitude et supprimé par un bruit lissé de même RMS, ce
qui désigne l'énergie haute fréquence ; les biais de la couche finale ne
l'expliquent pas. Les corruptions naturelles départagent les modèles : S3 domine
sous bruit et flou, S2 sous luminosité et contraste. L'augmentation ordinaire
atteint 98,06 % en propre mais 9,54 % sous FGSM, et la réestimation BatchNorm
coûte 0,65 point à S3 : le coût propre est porté par les poids.

- Artefacts : `results/q3/` (`audit.json`, `multiseed.json`, `sweep_all_splits.json`,
  `adv_calibration.json`, `posthoc_attack.json`, `xai_baseline.json`,
  `strong_attack.json`, `variants.json`, `protocol.json`, `revision_attacks.json`,
  `corruptions.json`, `mechanism.json`, `xai_attack.json`, `bn_recalibration.json`,
  `variants_multiseed.json`, `aug_baseline.json`, `transfer_attack.json`,
  `freq_sweep.json`, `pgd_eps010.json`, `signed_calibration.json`)
- Mini-article IEEE : source LaTeX et PDF conservés localement, non publiés sur GitHub.

