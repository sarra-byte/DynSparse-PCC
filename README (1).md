# DynSparse-PCC V1 — prototype non validé sur matériel

## Parametres :

python test.py \
  --filedir '/mnt/d/SDA-s1/SDA-s3/s3-2026/TDM-Avance/projet/DynSparse-PCC/Dataset/testdata/8iVFB/longdress_vox10_1300.ply' \
  --outdir ./output/dense/dense/longdress_vox10_1300 \
  --resultdir ./results/dense/longdress_vox10_1300 \
  --scaling_factor 1.0 \
  --rho 1.0 \
  --res 1024 \
  --mode dense \
  --max_rates 7 \
  --repeats 3 \
  --threads 2 \
  --energy_source energibridge \
  --eb_path '/mnt/d/SDA-s1/SDA-s3/s3-2026/TDM-Avance/projet/EnergieBridge/energibridge.exe' \
  --eb_interval 500
  

Copier les trois fichiers Python dans la racine du clone officiel, après sauvegarde de test.py. Garder le reste du dépôt intact. Utiliser votre environnement CPU existant et installer psutil si nécessaire. Lancer depuis la racine, avec des chemins sans espaces (coder.py upstream utilise des commandes shell non protégées).

Exemple : export OMP_NUM_THREADS=2; export MKL_NUM_THREADS=2; export OPENBLAS_NUM_THREADS=2
python test.py --filedir /chemin/scene.ply --resultdir results/smoke --mode dense --max_rates 1 --repeats 1 --min-seconds 0
Pour les mesures, ajouter --energy_source energibridge --eb_path /mnt/c/chemin/energibridge.exe --min-seconds 5 --repeats 5. Le compteur doit être cumulatif; rollover refusé sauf plage vérifiée passée avec --eb_wrap_j. Vérifier les CSV bruts et le cycle de vie du processus Windows. La commande ping auxiliaire est bornée à environ 600 s et peut survivre temporairement à l'arrêt du monitor; ne pas utiliser pour mesures finales avant validation de la fermeture. Aucun taskkill global.
Modes dense, mask, static, dynamic. --ratio .125 ou .25 ; --scope encoder/decoder/both. Dynamic nécessite --threshold-low et --threshold-high déterminés sur validation; la géométrie utilisée est l'occupation moyenne des cellules 8^3 occupées, pas une mesure validée de difficulté. Profil signalé par un octet. Les 3 modèles restent en RAM.

Limites: syntaxe vérifiée seulement. Pas de MinkowskiEngine/checkpoints/EB dans cet environnement. MACs hérités du code fourni, à valider par microtests de kernel map. Mémoire RSS échantillonnée et non mémoire physique Windows. Mesures répétées à chaud, incluent boucle de mesure; énergie sous-phases non disponible, seulement latence. Pas de partitionnement par tile, pas de fine-tuning, seuils non appris, pas de garantie d'équivalence ou de gain. Vérifier identité dense vs officiel, puis masque vs physique à tolérance numérique avant de lancer les campagnes. Utiliser des dossiers distincts par essai; ne pas mélanger validation et test. Les mesures invalides ne doivent pas être remplacées par zéro. Le CSV raw.csv contient une ligne par bloc de répétitions; D1/D2 et MACs issus d'une passe séparée et recopiés, non de nouvelles mesures indépendantes. summary.csv contient uniquement des médianes exploratoires; analyser la variabilité à partir de raw.csv.
