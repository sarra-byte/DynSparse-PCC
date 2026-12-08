# DynSparse-PCC

**Structured Channel Pruning for Neural Point Cloud Geometry Compression**

HOMADA Sarra · BELAALIA Salma — Data Sciences and Analytics, Faculté Polydisciplinaire de Safi, Maroc.

## Objectif

DynSparse-PCC étudie la réduction du coût d’inférence du codec neuronal [PCGCv2](https://github.com/NJUVISION/PCGCv2), fondé sur des convolutions 3D creuses. L’objectif est de déterminer dans quelle mesure le pruning structuré permet de préserver la qualité de reconstruction tout en réduisant la complexité, la latence et la consommation énergétique réelle, sans réentraînement.

Les deux méthodes peuvent offrir un compromis entre qualité, débit, énergie, latence et coût de calcul. Ce compromis dépend du taux de pruning, du checkpoint, du nuage et du matériel ; aucune méthode n’est systématiquement supérieure.

## Méthodes

| Méthode | Principe et avantages | Limites |
|---|---|---|
| Interface Inception-ResNet | Sélection locale selon les normes L1 des poids producteurs et consommateurs ; préserve les largeurs externes des blocs. | Périmètre interne limité et arrondis locaux du budget. |
| Global L1 | Classement global des canaux selon la norme L1 des filtres producteurs, avec respect des dépendances ; périmètre plus large. | Sensibilité à la taille des filtres et contraintes structurelles. |

La sélection est effectuée avant l’inférence, pour chaque checkpoint et ratio. Trois modes sont disponibles : **Dense** (référence originale), **Mask** (mise à zéro sans réduction des dimensions) et **Physic** (suppression physique des canaux). Mask ne garantit pas de gain matériel ; Physic réduit les dimensions exécutées mais peut dégrader la qualité.

Les ratios étudiés sont 6,25 %, 12,5 %, 25 % et 50 %. Tout ratio `0 <= ratio < 1` peut être demandé, sous réserve du budget structurel réalisable. Le taux effectif peut différer du taux nominal.

## Environnement et données

- Intel Core i7-6500U, 2 cœurs / 4 threads matériels ; exécution CPU avec 2 threads PyTorch.
- Windows 10, Ubuntu sous WSL2, Conda `pcgcv2-cpu` ; versions historiques : Python 3.8, PyTorch 1.8.1, MinkowskiEngine 0.5.4 CPU.
- EnergiBridge sous Windows, intervalle cible de 500 ms.
- Dataset dans `PCGCv2-official/Dataset/testdata/` : 8iVFB (Longdress, Loot, Redandblack, Soldier) et MVUB (Andrew, David, Phil, Sarah).

Installer les dépendances du codec amont, les checkpoints officiels et [EnergiBridge](https://github.com/tdurieux/EnergiBridge). Adapter les chemins à la machine locale.

## Organisation du dépôt

```text
DynSparse-PCC/
├── README.md
└── PCGCv2-official/
    ├── Dataset/testdata/{8iVFB,MVUB}/
    ├── ckpts/
    ├── test.py                 # Expériences et agrégation
    ├── dyn_pruning.py          # Interface
    ├── global_l1_pruning.py    # Global L1
    ├── instrumentation.py     # Énergie, MACs, mémoire
    ├── safe_runs.py           # Gestion des expériences
    ├── plot_results.py        # Comparaisons Interface
    ├── plot_global_l1.py       # Comparaisons Global L1
    ├── output/                # Bitstreams et PLY reconstruits
    └── results/               # Mesures, logs et figures
```

## Reproduction

```bash
git clone https://github.com/sarra-byte/DynSparse-PCC.git
cd DynSparse-PCC/PCGCv2-official
conda activate pcgcv2-cpu
```

Exemple Global L1 Physic à 25 % (avec une baseline Dense existante) :

```bash
python -u test.py \
  --filedir ./Dataset/testdata/8iVFB/redandblack_vox10_1550.ply \
  --outdir ./output/redandblack_vox10_1550-25pct/global_l1_physic \
  --resultdir ./results/redandblack_vox10_1550-25pct/global_l1_physic \
  --method global_l1 --mode physic --ratio 0.25 \
  --scaling_factor 1.0 --rho 1.0 --res 1024 \
  --max_rates 7 --repeats 3 --threads 2 \
  --energy_source energibridge \
  --eb_path ../../EnergieBridge/energibridge.exe \
  --eb_interval 500 \
  --baseline-dir ./results/redandblack_vox10_1550-dense/dense
```

Pour Interface, utiliser `--method interface` et les dossiers `physic/`. Pour Mask, utiliser `--mode mask` et les dossiers `mask/` ou `global_l1_mask/`. Pour créer Dense, utiliser `--mode dense`, retirer `--method`, `--ratio` et `--baseline-dir`, et choisir les dossiers `<nuage>-dense/dense/`. Ne pas recréer une référence existante sans nécessité.

| Paramètre | Rôle |
|---|---|
| `filedir`, `outdir`, `resultdir` | PLY original, produits du codec, mesures expérimentales. |
| `method`, `mode`, `ratio` | Méthode, mode et fraction nominale supprimée. |
| `scaling_factor=1`, `rho=1` | Échelle des coordonnées et facteur cible de reconstruction. |
| `res=1024` | Résolution de référence des métriques géométriques. |
| `max_rates=7`, `repeats=3` | Sept checkpoints, trois répétitions chacun (21 cycles principaux). |
| `threads=2` | Threads intra-op PyTorch. |
| `energy_source`, `eb_path`, `eb_interval` | Source, exécutable et période de mesure en ms. |
| `baseline-dir` | Référence Dense du même nuage. |
| `--overwrite` | Relancer une configuration existante avec archivage selon le mécanisme du projet. |

Pour un autre nuage ou ratio, adapter le PLY et les noms des dossiers. Conserver les mêmes checkpoints, données, versions, paramètres et conditions matérielles pour reproduire le protocole ; la latence et l’énergie restent variables.

## Résultats et comparaisons

Les chemins suivants sont relatifs à `PCGCv2-official/`. Pour chaque nuage et ratio exécuté :

```text
results/<nuage>-dense/dense/
results/<nuage>-<ratio>pct/{mask,physic,global_l1_mask,global_l1_physic}/
```

Les mêmes chemins sous `output/` contiennent les fichiers `r1_C.bin`, `r1_F.bin`, `r1_H.bin`, `r1_num_points.bin` (bitstream) et `r1_dec.ply` (reconstruction), pour les checkpoints r1 à r7.

Dans `results/`, `config.json` conserve la configuration ; `raw.csv` la synthèse par checkpoint ; `repetitions.csv`, `statistics.csv` et `diagnostics.csv` les répétitions, la variabilité et la validité ; les traces EnergiBridge et logs conservent les acquisitions brutes. `pruning_structure.csv` décrit la structure prunée.

### Localisation des figures par méthode et nuage

```text
results/comparaisons/
├── andrew_vox9_frame0000-948800f9444a/
├── david_vox9_frame0000-a2dd858d4b9b/
├── longdress_vox10_1300-d0be3142fa91/
├── loot_vox10_1200-89be27728569/
├── phil_vox9_frame0139-94e7ba5c56ba/
├── redandblack_vox10_1550-717773181172/
├── sarah_vox9_frame0023-91ce66c1700e/
└── soldier_vox10_0690-cb578c6f27c9/
```

Global L1 : destinations des comparaisons finales, après génération réussie.

```text
results/comparaison-global-l1/
├── redandblack_vox10_1550/
├── soldier_vox10_0690/
├── david_vox9_frame0000/
└── phil_vox9_frame0139/
```

Chaque comparaison regroupe les figures dans `qualite/`, `complexite/`, `latence/` et `energie/`, avec les données CSV disponibles. Les dossiers présents dépendent des expériences terminées.

### Régénération des figures

```bash
python plot_results.py \
  --current ./results/redandblack_vox10_1550-dense/dense \
  --baseline-dir ./results/redandblack_vox10_1550-dense/dense
```

```bash
python plot_global_l1.py --runs \
  ./results/redandblack_vox10_1550-dense/dense \
  ./results/redandblack_vox10_1550-6.25pct/global_l1_physic \
  ./results/redandblack_vox10_1550-12.5pct/global_l1_physic \
  ./results/redandblack_vox10_1550-25pct/global_l1_physic \
  ./results/redandblack_vox10_1550-50pct/global_l1_physic \
  --out ./results/comparaison-global-l1/redandblack_vox10_1550
```

## Évaluation scientifique

Les mesures comprennent le débit réel (bit/point), PSNR D1/D2 (dB), MACs des convolutions creuses, paramètres, latence (s), énergie (J), puissance (W) et pic RSS (MiB). Le coût théorique d’une convolution est le nombre de paires de coordonnées actives multiplié par ses nombres de canaux d’entrée et de sortie.

L’énergie correspond au compteur CPU package sur les fenêtres d’encodage et de décodage, sans soustraction du repos ; elle ne représente pas la consommation totale à la prise. Les acquisitions invalides sont signalées, jamais assimilées à zéro. La récupération énergétique par lots doit être distinguée des acquisitions uniques.

Comparer à débit ou qualité comparable, avec valeurs absolues, variabilité et effectifs valides. Les anciennes baselines de protocole différent ne permettent que des comparaisons descriptives. Une baisse des MACs ne garantit pas une baisse proportionnelle de l’énergie : les accès mémoire, les opérations sparse et le matériel interviennent également.

L’analyse vise les compromis qualité–énergie, latence–énergie et qualité–calcul, ainsi que les écarts théorie–matériel. Rapporter aussi les échecs et les absences de gain. L’ablation indépendante par couche et précision reste non réalisée ; les ratios constituent l’étude de sensibilité disponible. Ne pas optimiser les paramètres sur les scènes de test.

## Références

- [PCGCv2 — Neural Point Cloud Geometry Compression](https://github.com/NJUVISION/PCGCv2)
- [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine)
- [EnergiBridge](https://github.com/tdurieux/EnergiBridge)
