# DynSparse-PCC

**Structured Channel Pruning for Neural Point Cloud Geometry Compression**

**HOMADA Sarra · BELAALIA Salma**  
Data Sciences and Analytics — Faculté Polydisciplinaire de Safi, Maroc

## Présentation

DynSparse-PCC est un projet de recherche consacré à l'optimisation du codec neuronal de géométrie de nuages de points [PCGCv2](https://github.com/NJUVISION/PCGCv2), fondé sur des convolutions tridimensionnelles creuses. Il étudie la réduction physique du nombre de canaux du réseau, sans réentraînement, afin de réduire le coût d'inférence tout en préservant la qualité de reconstruction.

L'étude associe l'évaluation débit–distorsion, la complexité théorique, les mesures matérielles de latence et d'énergie, la décomposition des coûts entre encodeur et décodeur et l'analyse des propriétés géométriques locales des nuages de points.

## Méthodes

| Configuration | Principe |
|---|---|
| Dense | Codec original non pruné, conservant ses convolutions spatialement creuses. |
| Interface L1 | Sélection locale des canaux internes des blocs Inception-ResNet à partir des normes L1 des poids producteurs et consommateurs, avec conservation des dimensions externes. |
| Global L1 | Classement global des groupes de canaux selon les normes L1 des filtres producteurs, en respectant les dépendances structurelles du réseau. |

Le mode `physic` supprime physiquement les canaux sélectionnés et adapte les dimensions des couches dépendantes. Le mode `mask`, disponible pour les expérimentations complémentaires, met les poids concernés à zéro sans réduire les dimensions des tenseurs. L'évaluation principale porte sur le pruning physique statique.

Les ratios nominaux étudiés sont **6,25 %, 12,5 %, 25 % et 50 %**. Le taux effectif dépend des contraintes structurelles et des arrondis du budget de pruning.

## Protocole expérimental

| Paramètre | Configuration |
|---|---|
| Codec | PCGCv2 |
| Processeur | Intel Core i7-6500U, 2 cœurs / 4 threads matériels |
| Environnement | Windows 10, Ubuntu sous WSL2, Conda `pcgcv2-cpu` |
| Logiciels | Python 3.8, PyTorch 1.8.1, MinkowskiEngine 0.5.4 CPU |
| Threads PyTorch | 2 |
| Checkpoints | R1 à R7 |
| Répétitions | 3 par configuration |
| Mesure énergétique | EnergiBridge, intervalle cible de 500 ms |
| Échelle / rho / résolution de référence | 1.0 / 1.0 / 1024 |

### Données d'évaluation

| Dataset | Nuages de points |
|---|---|
| 8iVFB (vox10) | Longdress, Loot, Redandblack |
| MVUB (vox9) | David, Phil, Sarah |

Le protocole principal comprend 6 scènes × 7 checkpoints × (1 référence Dense + 2 méthodes × 4 ratios), soit **378 configurations et 1 134 répétitions principales**. Les éventuelles acquisitions énergétiques complémentaires ne constituent pas des répétitions principales supplémentaires.


## Organisation réelle des résultats

Les chemins suivants reproduisent le contenu de l’archive `results(3).zip`. Les suffixes ajoutés lors du téléchargement des scripts (par exemple `(1)` ou `(7)`) ne font pas partie des noms utilisés par leurs imports Python.

```text
results/
├── Résultats-details-de-chaque-nuage/
└── Résultats-de-comparaison-obtenu/
    ├── comparaison-de-methode-interfaces/
    ├── comparaison-de-methode-global-l1/
    └── comparaison_de_methodes/
        ├── courbes-cahier_par_scene/
        ├── courbes_de_article_par_scene/
        ├── comparaison_6_25/
        │   └── article_par_scene/
        └── structural_analysis_v3/
```

Les noms archivés diffèrent de certaines destinations par défaut des scripts. Les commandes de reproduction ci-dessous distinguent les deux.

### Résultats-details-de-chaque-nuage

Les 30 dossiers suivants contiennent les mesures individuelles des six scènes, pour Dense et les quatre taux. Les sous-dossiers réellement présents sont indiqués dans le tableau.

| Dossier | Sous-dossiers expérimentaux |
|---|---|
| `david_vox9_frame0000-12.5pct` | `global_l1_physic`, `physic` |
| `david_vox9_frame0000-25pct` | `global_l1_physic`, `physic` |
| `david_vox9_frame0000-50pct` | `global_l1_physic`, `physic` |
| `david_vox9_frame0000-6.25pct` | `global_l1_physic`, `physic` |
| `david_vox9_frame0000-dense` | `dense` |
| `longdress_vox10_1300-12.5pct` | `global_l1_mask`, `global_l1_physic`, `mask`, `physic` |
| `longdress_vox10_1300-25pct` | `global_l1_mask`, `global_l1_physic`, `mask`, `physic` |
| `longdress_vox10_1300-50pct` | `global_l1_mask`, `global_l1_physic`, `mask`, `physic` |
| `longdress_vox10_1300-6.25pct` | `global_l1_mask`, `global_l1_physic`, `mask`, `physic` |
| `longdress_vox10_1300-dense` | `dense` |
| `loot_vox10_1200-12.5pct` | `global_l1_physic`, `mask`, `physic` |
| `loot_vox10_1200-25pct` | `global_l1_physic`, `mask`, `physic` |
| `loot_vox10_1200-50pct` | `global_l1_physic`, `mask`, `physic` |
| `loot_vox10_1200-6.25pct` | `global_l1_physic`, `mask`, `physic` |
| `loot_vox10_1200-dense` | `dense` |
| `phil_vox9_frame0139-12.5pct` | `global_l1_physic`, `physic` |
| `phil_vox9_frame0139-25pct` | `global_l1_physic`, `physic` |
| `phil_vox9_frame0139-50pct` | `global_l1_physic`, `physic` |
| `phil_vox9_frame0139-6.25pct` | `global_l1_physic`, `physic` |
| `phil_vox9_frame0139-dense` | `dense` |
| `redandblack_vox10_1550-12.5pct` | `global_l1_physic`, `physic` |
| `redandblack_vox10_1550-25pct` | `global_l1_physic`, `physic` |
| `redandblack_vox10_1550-50pct` | `global_l1_physic`, `physic` |
| `redandblack_vox10_1550-6.25pct` | `global_l1_physic`, `physic` |
| `redandblack_vox10_1550-dense` | `dense` |
| `sarah_vox9_frame0023-12.5pct` | `global_l1_physic`, `physic` |
| `sarah_vox9_frame0023-25pct` | `global_l1_physic`, `physic` |
| `sarah_vox9_frame0023-50pct` | `global_l1_physic`, `physic` |
| `sarah_vox9_frame0023-6.25pct` | `global_l1_physic`, `physic` |
| `sarah_vox9_frame0023-dense` | `dense` |

`dense` : référence originale ; `physic` : Interface L1 physique ; `mask` : Interface L1 masqué ; `global_l1_physic` : Global L1 physique ; `global_l1_mask` : Global L1 masqué. L’archive contient 54 expériences physiques ou Dense et 12 expériences de masquage complémentaires.

### Fichiers des expériences

| Fichier | Contenu |
|---|---|
| `config.json` | Paramètres et identité des entrées et checkpoints selon la version du protocole. |
| `raw.csv`, `summary.csv` | Médianes par checkpoint (7 lignes pour une expérience complète). |
| `repetitions.csv` | Mesures individuelles (21 lignes attendues). |
| `statistics.csv` | Moyenne, médiane, écart-type et nombre de valeurs disponibles. |
| `diagnostics.csv` | Validité des fenêtres, raisons d’invalidation, traces et informations de récupération selon la version. |
| `pruning_structure.csv` | Paramètres, canaux éligibles, sélectionnés, supprimés ou masqués, sparsité effective. |
| `pruning_analysis.csv` | Comparaison avant/après pruning lorsqu’une référence compatible est disponible. |
| `pruning_comparison.json` | Traçabilité de cette comparaison. |
| `*_energibridge.csv` | Échantillons énergétiques bruts. |
| `*_energibridge.csv.log` | Messages et erreurs du moniteur. |
| `*_recovery*.csv` | Traces ou résumés des acquisitions de récupération, lorsqu’elles existent. |
| `rd.jpg` | PSNR D1/D2 selon le débit réel. |
| `latency.png` / `.pdf` | Latence encodeur, décodeur et totale. |
| `energy.png` / `.pdf` | Énergie par phase et totale. |
| `power.png` / `.pdf` | Puissance moyenne et repos. |
| `macs.png` / `.pdf` | MACs encodeur et décodeur. |
| `energy_psnr.png` / `.pdf` | Énergie selon PSNR D1. |
| `energy_per_point.png` / `.pdf` | Énergie par million de points. |
| `memory.png` / `.pdf` | Pic RSS. |
| `parameters.png` / `.pdf` | Nombre de paramètres. |
| `phases.png` / `.pdf` | Temps des sous-phases instrumentées. |

Les fichiers optionnels ne sont pas nécessairement présents dans tous les dossiers. Les noms des traces incluent le checkpoint, la répétition et parfois un identifiant d’exécution.

### Résultats-de-comparaison-obtenu

#### comparaison-de-methode-interfaces

Comparaisons Dense et Interface L1, organisées dans les dossiers suivants :

- `david_vox9_frame0000-a2dd858d4b9b`
- `longdress_vox10_1300-d0be3142fa91`
- `loot_vox10_1200-89be27728569`
- `phil_vox9_frame0139-94e7ba5c56ba`
- `redandblack_vox10_1550-717773181172`
- `sarah_vox9_frame0023-91ce66c1700e`

#### comparaison-de-methode-global-l1

Comparaisons Dense et Global L1, organisées par scène :

- `david_vox9_frame0000`
- `longdress_vox10_1300`
- `loot_vox10_1200`
- `phil_vox9_frame0139`
- `redandblack_vox10_1550`
- `sarah_vox9_frame0023`

Les deux familles contiennent `donnees_combinees.csv` (données des courbes), `README.txt` (sélection des expériences) et les sous-dossiers de figures suivants. Les figures existent en JPG et PDF.

| Sous-dossier | Figure (sans extension) | Signification |
|---|---|---|
| `complexite/` | `10_MACs_codec` | MACs totaux |
| `complexite/` | `11_MACs_encodeur` | MACs encodeur |
| `complexite/` | `12_MACs_decodeur` | MACs décodeur |
| `complexite/` | `13_memoire` | Pic RSS |
| `complexite/` | `14_parametres` | Paramètres |
| `complexite/` | `15_parametres_non_nuls` | Paramètres non nuls |
| `complexite/` | `20_gain_MACs` | Gain MACs |
| `energie/` | `01_energie_codec` | Énergie totale |
| `energie/` | `05_energie_encodeur` | Énergie encodeur |
| `energie/` | `06_energie_decodeur` | Énergie décodeur |
| `energie/` | `09_puissance_codec` | Puissance |
| `energie/` | `17_energie_normalisee` | Énergie normalisée |
| `energie/` | `18_gain_energie` | Gain énergétique |
| `energie/` | `21_energie_avec_ecart_type` | Variabilité énergétique |
| `energie/` | `23_energie_qualite_D1` | Compromis énergie–D1 |
| `energie/` | `24_energie_qualite_D2` | Compromis énergie–D2 |
| `latence/` | `02_latence_codec` | Latence totale |
| `latence/` | `07_latence_encodeur` | Latence encodeur |
| `latence/` | `08_latence_decodeur` | Latence décodeur |
| `latence/` | `19_gain_latence` | Gain de latence |
| `latence/` | `22_latence_avec_ecart_type` | Variabilité de latence |
| `qualite/` | `03_RD_D1` | Débit–distorsion D1 |
| `qualite/` | `04_RD_D2` | Débit–distorsion D2 |
| `qualite/` | `16_debit` | Débit |
| `qualite/` | `25_MSE_D1` | MSE D1 |
| `qualite/` | `26_MSE_D2` | MSE D2 |

#### comparaison_de_methodes

Ce dossier compare directement Dense, Interface L1 et Global L1.

Les figures placées directement à sa racine sont :

- `comparaison_12_5`, `comparaison_25`, `comparaison_50` : moyennes des six scènes, six métriques selon le checkpoint.
- `RD_D1_12_5`, `RD_D1_25`, `RD_D1_50` et leurs équivalents `RD_D2_*` : courbes débit–distorsion séparées par scène.
- `synthese_R7` : synthèse moyenne au checkpoint R7 selon le ratio.
- `compromis_R7` : variation de PSNR D1 et gain de latence à R7, séparément par scène.

Ces figures sont au format PDF et PNG. Les moyennes interscènes ne remplacent pas les analyses par scène de l’article.

##### courbes-cahier_par_scene

Contient `mesures.csv` (378 configurations), `repetitions.csv` (1 134 répétitions principales), `audit_sources.csv` (contrôle des sources et des médianes), ainsi que six dossiers portant les noms exacts des scènes indiqués dans la section Données d’évaluation.

| Fichier dans chaque scène | Contenu |
|---|---|
| `mesures.csv` | 63 configurations de la scène, quatre ratios inclus. |
| `ablation_appariee.csv` | Comparaisons avec Dense au même checkpoint, pour 12,5 %, 25 % et 50 %. |
| `qualite_energie_D1` | Compromis D1–énergie. |
| `qualite_energie_D2` | Compromis D2–énergie. |
| `latence_energie` | Compromis latence–énergie. |
| `qualite_calcul_D1` | Compromis D1–MACs. |
| `qualite_calcul_D2` | Compromis D2–MACs. |
| `ablation_generale` | Pertes D1/D2 et gains MACs, latence, énergie, mémoire et paramètres. |
| `ecarts_theorie_materiel` | Gain matériel moins gain MACs, en points de pourcentage. |

Les sept familles de figures sont en PDF et PNG, avec trois panneaux de ratios pour les compromis. Une réduction de MACs ne garantit pas un gain matériel proportionnel.

##### courbes_de_article_par_scene

Contient les trois CSV consolidés précédents et `original_features.csv`, `reconstruction_features.csv`, `local_sensitivity.csv`, `contrastes.csv`, `audit.csv` issus de l’analyse structurelle ou calculés à partir de celle-ci.

Dans chacun des six dossiers de scène :

| Fichier | Contenu |
|---|---|
| `mesures.csv` | Mesures sélectionnées de la scène. |
| `phases.csv` | Latence, énergie et GMAC séparés par phase. |
| `comparaison_12_5`, `comparaison_25`, `comparaison_50` | Six métriques des trois méthodes selon R1–R7. |
| `RD_D1_12_5`, `RD_D1_25`, `RD_D1_50` | PSNR D1 selon le débit réel. |
| `RD_D2_12_5`, `RD_D2_25`, `RD_D2_50` | PSNR D2 selon le débit réel. |
| `phases_12_5`, `phases_25`, `phases_50` | Coûts encodeur/décodeur. |
| `structure_<scene_courte>_50` | Cinq descripteurs des reconstructions à 50 %, avec référence originale. |
| `sens_<scene_courte>_50` | Contraste de sensibilité locale à 50 %. |

Les figures sont en PDF et PNG. Le nom court est `david`, `longdress`, `loot`, `phil`, `redandblack` ou `sarah`.

##### comparaison_6_25/article_par_scene

Complément numérique à 6,25 %. Contient `mesures.csv`, `repetitions.csv`, `audit_sources.csv` et six dossiers de scène avec `mesures.csv`, `phases.csv`, `comparaison_6_25`, `RD_D1_6_25`, `RD_D2_6_25`, `phases_6_25` (figures PDF et PNG).

##### structural_analysis_v3

| Fichier | Contenu |
|---|---|
| `settings.json` | Paramètres de l’analyse. |
| `original_features.csv` | Descripteurs des six originaux. |
| `reconstruction_features.csv` | Descripteurs des reconstructions. |
| `local_sensitivity.csv` | Erreurs locales par quartiles des descripteurs originaux. |
| `correlations.csv` | Corrélations exploratoires de Spearman. |
| `audit.csv` | Traçabilité des entrées. |
| `COMPLETE.txt` | Indicateur de fin d’analyse. |
| `figures/01_originals/` | Comparaison des originaux. |
| `figures/02_structure/` | Descripteurs absolus et différences avec Dense. |
| `figures/03_local_sensitivity/` | Sensibilité locale des deux méthodes. |
| `figures/04_quality/` | Qualité débit–distorsion. |
| `figures/05_correlations/` | Corrélations avec les pertes D1/D2. |

Les cinq PDF `01_originals.pdf`, `02_structure.pdf`, `03_local_sensitivity.pdf`, `04_quality.pdf`, `05_correlations.pdf` regroupent les figures correspondantes dans `figures/`.

## Scripts Python du projet

Seuls les onze scripts transmis dans la dernière série de fichiers sont documentés ici. Les noms ci-dessous sont ceux utilisés dans le projet, sans suffixes de téléchargement.

| Script | Fonction |
|---|---|
| `test.py` | Exécute Dense, Interface L1 ou Global L1 ; charge les checkpoints, encode, décode, mesure les coûts et la qualité, sauvegarde et agrège les répétitions. |
| `interface_l1_pruning.py` | `score`, `narrow`, `prune` : importance L1 des interfaces, réduction des convolutions et pruning ; `geometry_score` : indicateur géométrique exploratoire, sans décision dynamique. |
| `global_l1_pruning.py` | `prune_global_l1` : sélection globale des groupes, respect des dépendances et suppression ou masquage des canaux. |
| `instrumentation.py` | `MemProbe`, `MacCounter`, `EnergiBridgeMonitor` : mémoire RSS, MACs creux et acquisition énergétique synchronisée. |
| `safe_runs.py` | `archive_run` : vérifie les chemins et archive les anciennes expériences lors de `--overwrite` dans `archives_experiences/`. |
| `plot_results.py` | Comparaisons Interface L1 et Dense, contrôle de compatibilité, figures et CSV ; destination automatique `results/comparaisons/`. |
| `plot_global_l1.py` | Comparaisons Global L1 et Dense, vérification de la référence et des checkpoints ; destination automatique `results/comparaison-global-l1/`. |
| `structural_analysis_v3.py` | Vérifie les entrées PLY et CSV, calcule les descripteurs, la sensibilité et les corrélations ; génère les figures structurelles. |
| `generer-courbes.py` | Lit `mesures.csv` dans son propre dossier, filtre 294 configurations (Dense et trois ratios), produit `moyennes_six_scenes.csv`, les comparaisons moyennes, RD par scène, `synthese_R7` et `compromis_R7`. |
| `generer_ablation1.py` | Consolide et vérifie les 378 configurations et 1 134 répétitions ; génère les compromis et ablations dans `cahier_par_scene/`. |
| `generer_ablation2.py` | Importe `generer_ablation1`, génère les comparaisons, RD, phases et analyses structurelles dans `article_par_scene/`. Accepte les quatre ratios, `--numeric-only` et éventuellement `--ply-root`. |

## Fichiers de sortie du codec

En dehors de l’archive des mesures, `test.py` écrit dans le dossier indiqué par `--outdir` les fichiers `r1_C.bin`, `r1_F.bin`, `r1_H.bin`, `r1_num_points.bin` et `r1_dec.ply`, avec la même convention pour R2–R7. Ils correspondent aux coordonnées latentes compressées, caractéristiques compressées, informations auxiliaires, nombres de points et reconstruction PLY. Le PLY sauvegardé n’est pas une moyenne des répétitions.

## Installation

Installer Git LFS avant de récupérer les données volumineuses, puis cloner le dépôt :

```bash
git lfs install
git clone https://github.com/sarra-byte/DynSparse-PCC.git
cd DynSparse-PCC
git lfs pull
```

Si le codec est placé dans un sous-dossier `PCGCv2-official`, se positionner dans celui-ci. Installer les dépendances et checkpoints officiels de [PCGCv2](https://github.com/NJUVISION/PCGCv2), ainsi que [EnergiBridge](https://github.com/tdurieux/EnergiBridge) pour les mesures énergétiques.

```bash
conda activate pcgcv2-cpu
python test.py --help
```

Adapter le chemin de l'exécutable EnergiBridge à l'installation locale.

## Reproduction des expériences

Les exemples suivants utilisent Longdress. Les mêmes paramètres doivent être conservés pour les comparaisons entre méthodes.

### 1. Référence Dense

```bash
python -u test.py \
  --filedir ./Dataset/testdata/8iVFB/longdress_vox10_1300.ply \
  --outdir ./output/longdress_vox10_1300-dense/dense \
  --resultdir ./results/longdress_vox10_1300-dense/dense \
  --mode dense --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --repeats 3 --threads 2 \
  --energy_source energibridge \
  --eb_path ../../EnergieBridge/energibridge.exe --eb_interval 500
```

### 2. Interface L1 — pruning physique à 25 %

```bash
python -u test.py \
  --filedir ./Dataset/testdata/8iVFB/longdress_vox10_1300.ply \
  --outdir ./output/longdress_vox10_1300-25pct/physic \
  --resultdir ./results/longdress_vox10_1300-25pct/physic \
  --method interface --mode physic --ratio 0.25 \
  --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --repeats 3 --threads 2 \
  --energy_source energibridge \
  --eb_path ../../EnergieBridge/energibridge.exe --eb_interval 500 \
  --baseline-dir ./results/longdress_vox10_1300-dense/dense
```

### 3. Global L1 — pruning physique à 25 %

```bash
python -u test.py \
  --filedir ./Dataset/testdata/8iVFB/longdress_vox10_1300.ply \
  --outdir ./output/longdress_vox10_1300-25pct/global_l1_physic \
  --resultdir ./results/longdress_vox10_1300-25pct/global_l1_physic \
  --method global_l1 --mode physic --ratio 0.25 \
  --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --repeats 3 --threads 2 \
  --energy_source energibridge \
  --eb_path ../../EnergieBridge/energibridge.exe --eb_interval 500 \
  --baseline-dir ./results/longdress_vox10_1300-dense/dense
```

Pour les autres ratios, utiliser `0.0625`, `0.125` ou `0.5` et adapter les dossiers (`6.25pct`, `12.5pct`, `50pct`). Pour les autres scènes, adapter le fichier PLY et les chemins de sortie. Utiliser `--energy_source none` uniquement pour les essais sans acquisition énergétique. Une référence Dense compatible peut être réutilisée.


## Mesures et résultats

| Métrique | Unité / signification |
|---|---|
| Débit | Bits par point original (bpp), calculé à partir du bitstream |
| PSNR D1 / D2 | dB, qualité géométrique point-à-point / point-à-plan |
| MACs | Multiplications-accumulations des convolutions creuses |
| Paramètres | Nombre de paramètres du réseau |
| Latence | Secondes, encodage et décodage |
| Énergie | Joules, énergie CPU package |
| Puissance | Watts, énergie rapportée à la durée de mesure |
| Mémoire | MiB, pic RSS du processus et de ses descendants |

Les MACs sont estimés à partir du nombre de paires de coordonnées actives et des dimensions des canaux des convolutions. Ils ne couvrent pas toutes les opérations du codec. L'énergie CPU package est mesurée sans soustraction du repos et ne représente pas la consommation électrique totale de la machine. Les acquisitions invalides sont identifiées et exclues des agrégations énergétiques ; les acquisitions complémentaires par lots sont distinguées des acquisitions uniques.


## Reproduction des analyses complémentaires

Les commandes d’expérimentation précédentes créent les dossiers de travail du codec. L’archive finale a été réorganisée sous les deux dossiers français documentés plus haut. Ne pas renommer les résultats archivés pour exécuter les scripts : utiliser des destinations séparées et conserver les sources.

### Comparaisons par méthode

```bash
DETAIL='./results/Résultats-details-de-chaque-nuage'
python plot_results.py --current "$DETAIL/longdress_vox10_1300-dense/dense" --results-root "$DETAIL"
python plot_global_l1.py --current "$DETAIL/longdress_vox10_1300-25pct/global_l1_physic" --results-root "$DETAIL"
```

Les contrôles de compatibilité peuvent exclure certaines acquisitions historiques. Les destinations automatiques ne sont pas les noms des dossiers archivés.

### Analyse structurelle

À exécuter depuis la racine du codec avec les données et reconstructions aux chemins attendus par le script, avant réorganisation des mesures :

```bash
python structural_analysis_v3.py --dataset ./Dataset/testdata --check-only
python structural_analysis_v3.py --dataset ./Dataset/testdata --out ./results/structural_analysis --samples 20000 --k 32 --radius 0.01 --seed 42
```

La version V3 utilise un maximum de 20 000 ancrages, 32 voisins, un rayon normalisé de 0,01 et la graine 42. La normalisation est commune aux reconstructions d’une scène, à partir de la boîte englobante originale. Les cinq descripteurs sont le nombre de voisins, la variation de surface, la planéité, la rugosité et la linéarité. La sensibilité compare les distances supplémentaires par rapport à Dense dans les quartiles bas et hauts. Les corrélations sont exploratoires, pas causales.

### Analyses d’ablation et figures de l’article

Depuis la racine du codec, avec l’archive décompressée dans `results/` :

```bash
DEST='./results/Résultats-de-comparaison-obtenu/comparaison_de_methodes'
python -u generer_ablation1.py --results ./results --out "$DEST"
python -u generer_ablation2.py --results ./results --out "$DEST" --ratios 0.125 0.25 0.5
python -u generer_ablation2.py --results ./results --out "$DEST/comparaison_6_25" --ratios 0.0625 --numeric-only
```

Les deux premières commandes produisent `cahier_par_scene` et `article_par_scene`, correspondant aux dossiers archivés `courbes-cahier_par_scene` et `courbes_de_article_par_scene`. La deuxième commande exige une source unique `structural_analysis_v3` dans les résultats. Ne pas dupliquer les dossiers d’expériences dans `results/`, car la consolidation vérifie l’unicité des configurations.

Pour `generer-courbes.py`, placer une copie du CSV consolidé `mesures.csv` à côté du script avant de l’exécuter :

```bash
python generer-courbes.py
```

### Visualisations géométriques complémentaires

`generer_ablation2.py` peut également produire `maps_longdress.jpg`, `maps_loot.jpg`, `reconstruction_Longdress.jpg`, `reconstruction_Loot.jpg`, `C2C.jpg` et `C2C_statistics.csv` avec `--ply-root`. Cette option exige les PLY réels et le manifeste `visualisation_audit.csv` à côté du script. Ces fichiers ne sont pas attestés dans l’archive `results(3).zip` ; ils ne sont donc pas ajoutés à son arborescence. Le manifeste n’est pas fourni dans la dernière série de scripts. Les cartes utilisent des ancrages échantillonnés et des descripteurs calculés sur les coordonnées réelles. CloudCompare a servi à l’inspection initiale ; une équivalence numérique entre ses descripteurs et ceux de V3 n’est pas établie.

## Traitement des acquisitions invalides

Les fenêtres invalides sont exclues des agrégations énergétiques. La médiane des répétitions valides est utilisée pour Dense et les deux méthodes ; il ne s’agit pas d’une imputation des valeurs manquantes. La version actuelle de `test.py` tente une récupération énergétique séparée si nécessaire, avec une fenêtre cible de 20 intervalles et jusqu’à trois tentatives. L’énergie d’un lot valide est divisée par le nombre d’exécutions. Les mesures de qualité, latence et MACs du passage principal restent conservées. Les protocoles historiques peuvent différer. L’énergie CPU package n’est pas la consommation totale de la machine et le repos n’est pas soustrait de la mesure principale.

## Résultats et conclusions

Le décodeur est la cible prioritaire des futures optimisations, compte tenu de ses coûts observés en latence, énergie et MACs. Global L1 à 25 % préserve généralement la qualité à R7 tout en réduisant les coûts de calcul et d’énergie ; le gain mémoire dépend de la scène. À 50 %, une forte dégradation de qualité peut apparaître. L’article présente les courbes détaillées de David, Longdress et Loot et les tableaux des six scènes, avec l’analyse géométrique détaillée de Longdress et Loot. Les comparaisons au même checkpoint ne garantissent pas un débit identique.


## Limites et perspectives

L'étude porte sur le pruning physique statique sans réentraînement, sur une plateforme CPU et un ensemble de six scènes. Les différences de protocole d'acquisition énergétique doivent être prises en compte dans les comparaisons. Les ablations indépendantes par couche et précision numérique ainsi que la validation sur un ensemble indépendant restent à approfondir.

La perspective principale est le développement d'un pruning dynamique adapté aux caractéristiques géométriques locales et aux coûts matériels, avec une attention particulière au décodeur. Cette perspective est distincte des résultats statiques présentés ici.

## Références et ressources

- [PCGCv2 — Multiscale Point Cloud Geometry Compression](https://github.com/NJUVISION/PCGCv2)
- [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine)
- [EnergiBridge](https://github.com/tdurieux/EnergiBridge)
- [CloudCompare](https://www.cloudcompare.org/)

Les composants amont, checkpoints et jeux de données restent soumis à leurs licences et conditions d'utilisation respectives.
