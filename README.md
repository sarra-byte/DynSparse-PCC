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


```text
results/
├── Résultats-visualisation/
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

## Installation et reproduction énergétique ciblée

### Environnement et provenance

Les commandes suivantes ont été exécutées sur Windows/WSL2, Intel i7-6500U, Python 3.8.20, PyTorch 1.8.1 et MinkowskiEngine 0.5.4 CPU. Le clone était propre au départ ; l'environnement Conda existant `pcgcv2-cpu` a été réutilisé. Une installation complète de zéro n'a pas été validée. Les inventaires `environment.yml`, `conda_list.txt`, `pip_freeze.txt` et `environnement.txt` du ZIP accompagnant ce README décrivent cet environnement ; le YAML original contient un préfixe local à adapter et des dépendances pip non verrouillées. Pour une nouvelle installation, suivre les dépendances CPU de [PCGCv2](https://github.com/NJUVISION/PCGCv2) et [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine), puis vérifier `python test.py --help`.

**EnergiBridge :** version locale `0.0.7`, exécutable Windows accessible depuis WSL. [Release officielle v0.0.7](https://github.com/tdurieux/EnergiBridge/releases/tag/v0.0.7), tag relevé `a26dfab343ecc27606de14352482e97023c0d0e1`. SHA-256 du binaire réellement utilisé :

```text
5829436b2232c52af10b4c1db30e2eeb079afdd5825804a8ccea78d812264fa7
```

L'identité octet pour octet avec un asset officiel n'a pas été vérifiée. La version historique exacte du binaire n'est pas attestée par les anciens fichiers de configuration. Ne pas assimiler une version identique à un hash identique. Le chemin de l'exécutable est fourni par `EB_PATH`, sans dépendance à un dossier externe absent du dépôt. Le binaire n'est pas inclus dans le ZIP.

### Commits et protocoles historiques

| Commit | Rôle |
|---|---|
| `ef5e48a34759222de7dfcfb4e14ed8348e533ff1` | Parent de la révision adaptative, repère du code antérieur |
| `4e702e80e27600bedb1c1dab0a88adfb38ea2690` | Introduction retrouvée de `adaptive_recovery_v1` dans l'historique local |
| `f1ede026da3d636e3316fbd59a59c493106d85f2` | Révision ultérieure de test.py |
| `6a194ecb54956590c199fb0535f111ce9cf4906f` | Commit du clone propre initial |
| `ca0319e36da85469d27486c59ff441e966d6f1b6` | Commit publié et utilisé pour les trois nouvelles expériences |

Les repères historiques ne prouvent pas le commit exact de chaque acquisition ancienne. Les configurations historiques David Dense et Interface 12,5 % ne portent pas `energy_protocol_revision` ; elles correspondent à l'ancien protocole sans récupération adaptative attestée. Global L1 25 % porte `adaptive_recovery_v1`. Les différences sont documentées dans `evolution_protocole.patch` et `commits_protocoles.txt`. Les anciens résultats sont conservés sans modification ; les nouvelles mesures ne sont pas présentées comme une reproduction numérique exacte des anciennes.

### Préparer une copie de travail

Le clone superficiel ci-dessous a été testé au commit initial, puis le correctif a été appliqué et publié. La variante ci-dessous récupère directement le commit publié (non réexécutée ici). Utiliser un nouveau dossier et Git LFS installé.

```bash
GIT_LFS_SKIP_SMUDGE=1 git -c http.version=HTTP/1.1 clone --no-checkout https://github.com/sarra-byte/DynSparse-PCC.git DynSparse-PCC-reproduction
cd DynSparse-PCC-reproduction
GIT_LFS_SKIP_SMUDGE=1 git checkout --detach ca0319e36da85469d27486c59ff441e966d6f1b6
git lfs pull --include="Dataset/testdata/MVUB/david_vox9_frame0000.ply,ckpts/**" --exclude=""
git status --porcelain
conda activate pcgcv2-cpu
export PYTHONDONTWRITEBYTECODE=1
export REPRO_DIR="$HOME/reproductibilite_energie"
mkdir -p "$REPRO_DIR"
# Remplacer ce chemin par celui du binaire Windows installé.
export EB_PATH='/mnt/d/chemin/vers/energibridge.exe'
set -o pipefail
chmod +x ./tmc3 ./pc_error_d
ldd ./tmc3
ldd ./pc_error_d
python test.py --help
"$EB_PATH" --version
sha256sum "$EB_PATH"
sha256sum ./Dataset/testdata/MVUB/david_vox9_frame0000.ply ./ckpts/*.pth ./tmc3 ./pc_error_d
```

Comparer les empreintes aux fichiers `input_sha256.txt` et `codec_tools_sha256.txt` du ZIP. Vérifier que le binaire est accessible et que les bibliothèques de tmc3 et pc_error_d sont présentes. Test d'acquisition réalisé sous WSL :

```bash
"$EB_PATH" -o "$(wslpath -w "$REPRO_DIR/energibridge_test.csv")" -i 500 -- ping.exe -n 12 127.0.0.1
```

L'intervalle observé médian est de 500 ms, malgré le libellé ambigu de l'aide de cette version. Vérifier que la colonne `PACKAGE_ENERGY (J)` existe et progresse. Les résultats dépendent du matériel, de la charge système et de l'accès aux compteurs.

### Préserver les sorties existantes

Les destinations Global L1 sont imposées par le script. Dans le clone testé, les deux dossiers de résultats canoniques étaient absents, mais les sorties étaient présentes. Les sorties ont été déplacées vers une sauvegarde hors dépôt, sans suppression. Avant toute relance, vérifier les six destinations ci-dessous ; si des résultats existent, utiliser une autre copie de travail plutôt que les écraser.

```bash
export BACKUP_DIR="$REPRO_DIR/backup_output_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR/david_vox9_frame0000-25pct"
if [ -e ./output/david_vox9_frame0000-dense ]; then
  mv ./output/david_vox9_frame0000-dense "$BACKUP_DIR/"
fi
if [ -e ./output/david_vox9_frame0000-25pct/global_l1_physic ]; then
  mv ./output/david_vox9_frame0000-25pct/global_l1_physic "$BACKUP_DIR/david_vox9_frame0000-25pct/"
fi
```

### Commandes testées : David, R7 uniquement

`--only-rate 7` conserve l'identité du checkpoint R7 (nominal 0,4 bpp), contrairement à `--max_rates 1`. Les sept checkpoints restent nécessaires pour la vérification des empreintes. Exécuter Dense avant Global L1. Interface 12,5 % est un complément, non demandé initialement.

**Dense**

```bash
python -u test.py \
  --filedir ./Dataset/testdata/MVUB/david_vox9_frame0000.ply \
  --outdir ./output/david_vox9_frame0000-dense/dense \
  --resultdir ./results/david_vox9_frame0000-dense/dense \
  --mode dense \
  --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --only-rate 7 --repeats 3 --threads 2 \
  --warmup 0 --mem-period 0.1 --profiling simultaneous \
  --energy_source energibridge --eb_path "$EB_PATH" --eb_interval 500 \
  2>&1 | tee "$REPRO_DIR/dense_R7.log"
```

**Global L1 25 %**

```bash
python -u test.py \
  --filedir ./Dataset/testdata/MVUB/david_vox9_frame0000.ply \
  --outdir ./output/david_vox9_frame0000-25pct/global_l1_physic \
  --resultdir ./results/david_vox9_frame0000-25pct/global_l1_physic \
  --method global_l1 \
  --mode physic \
  --ratio 0.25 \
  --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --only-rate 7 --repeats 3 --threads 2 \
  --warmup 0 --mem-period 0.1 --profiling simultaneous \
  --energy_source energibridge --eb_path "$EB_PATH" --eb_interval 500 \
  --baseline-dir ./results/david_vox9_frame0000-dense/dense \
  2>&1 | tee "$REPRO_DIR/global_l1_25_R7.log"
```

**Interface 12,5 %**

```bash
python -u test.py \
  --filedir ./Dataset/testdata/MVUB/david_vox9_frame0000.ply \
  --outdir ./output/reproduction_R7/david_vox9_frame0000-12.5pct/physic \
  --resultdir ./results/reproduction_R7/david_vox9_frame0000-12.5pct/physic \
  --method interface \
  --mode physic \
  --ratio 0.125 \
  --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --only-rate 7 --repeats 3 --threads 2 \
  --warmup 0 --mem-period 0.1 --profiling simultaneous \
  --energy_source energibridge --eb_path "$EB_PATH" --eb_interval 500 \
  2>&1 | tee "$REPRO_DIR/interface_12_5_R7.log"
```

Après chaque commande, vérifier immédiatement `echo $?` (attendu 0). Les dossiers `diagnostics.csv` et `repetitions.csv` doivent contenir les répétitions 0, 1, 2 à R7 ; `raw.csv` doit contenir une ligne R7. Vérifier `enc_valid`, `dec_valid`, les valeurs finies et positives, les empreintes et le protocole dans `config.json`. Ne pas reprendre une ancienne expérience avec une configuration différente.

### Résultats de la nouvelle reproduction (médianes)

| Configuration | Énergie (J) | Latence (s) | RSS (MiB) | bpp | D1 (dB) | D2 (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Dense_R7 | 455.597 | 43.584 | 838.38 | 0.381769 | 72.9183 | 76.8766 |
| Interface_12_5_R7 | 359.001 | 35.526 | 827.56 | 0.381721 | 72.8471 | 76.6730 |
| Global_L1_25_R7 | 196.195 | 21.717 | 850.35 | 0.381769 | 72.9190 | 76.8774 |

Les neuf répétitions principales ont des fenêtres encodeur et décodeur valides. Une fenêtre de repos Interface (répétition 1) est invalide par insuffisance d'échantillons ; seule la puissance de repos est exclue, pas l'énergie brute du codec. Dense et Interface utilisent des acquisitions uniques ; Global L1 utilise des lots de récupération encodeur de 5, 4 et 5 exécutions, et des acquisitions uniques décodeur. Le même algorithme adaptatif est utilisé, mais les fenêtres effectives diffèrent. L'énergie de lot est divisée par le nombre d'exécutions, sans remplacer la latence principale. Les médianes des totaux sont calculées par répétition, non par addition des médianes des phases. La comparaison est descriptive, à ratios différents, sur un seul nuage et trois répétitions. Le RSS Global L1 augmente dans cette nouvelle mesure.

Le ZIP `DynSparse-PCC_Reproductibilite_Energie.zip` accompagnant ce README contient les configurations, traces, logs, inventaires et commandes ; il ne contient ni les nuages ni les checkpoints ni les CSV historiques déjà publiés. Les nouvelles mesures restent séparées des 1 134 répétitions historiques. L'audit fourni contrôle la cohérence des CSV et la monotonie des compteurs, sans recalcul indépendant des fenêtres interpolées.

## Reproduction des expériences complètes (R1–R7)

Les exemples suivants utilisent Longdress et illustrent les commandes de la version actuelle ; ils ne constituent pas une attestation de relance des mesures historiques. Les mêmes paramètres doivent être conservés pour les comparaisons entre méthodes.

### 1. Référence Dense

```bash
python -u test.py \
  --filedir ./Dataset/testdata/8iVFB/longdress_vox10_1300.ply \
  --outdir ./output/longdress_vox10_1300-dense/dense \
  --resultdir ./results/longdress_vox10_1300-dense/dense \
  --mode dense --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --repeats 3 --threads 2 \
  --energy_source energibridge \
  --eb_path "$EB_PATH" --eb_interval 500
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
  --eb_path "$EB_PATH" --eb_interval 500 \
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
  --eb_path "$EB_PATH" --eb_interval 500 \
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


