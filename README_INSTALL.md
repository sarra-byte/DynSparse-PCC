# DynSparse-PCC — uniforme uniquement
Copier les cinq fichiers Python à la racine PCGCv2, après sauvegarde Git. Ne pas écraser les checkpoints ni les anciens résultats. Cette mise à jour part de la copie locale instrumentée et rétablit le pruning uniforme du dépôt. Pas de --scope ni --allocation. Les modes sont dense, mask, physic. Idle fixe 5 s, inchangé depuis la dernière version locale. Les anciens essais à 10 s restent descriptifs uniquement.

Migration historique (copie, aucun effacement):
`python organiser_resultats.py`
La migration refuse les collisions et les doublons; lancer une seule fois. Les chemins config et traces historiques restent ceux de l'acquisition initiale. Les anciens résultats peuvent rester en place; les copies de même config sont dédupliquées dans les figures. Les essais non uniformes sont exclus, non supprimés. Les cellules MSE manquantes sont récupérées exclusivement des diagnostics, sans estimation depuis PSNR. Les fichiers d'origine restent intacts. Les autres colonnes numériques sont conservées à la précision CSV.

Nouvelles expériences: les commandes du fichier Commandes.txt sont des commandes indépendantes. Exécuter seulement celles non réalisées. Pour une reprise utiliser le même chemin et les mêmes paramètres, --resume. Ne pas reprendre une ancienne acquisition migrée dans un nouveau chemin: sa config conserve les chemins historiques.

Les courbes sont automatiquement actualisées après chaque expérience complète. Pour actualiser sans codec: `python plot_results.py --current ./results/longdress_vox10_1300-dense/dense`. Les figures sont dans results/comparaisons/<nuage>-<hash>/{qualite,energie,latence,complexite}. Les gains sont exclus lorsque le protocole diffère; les courbes descriptives portent un astérisque. Gains à checkpoint identique, pas à qualité égale. Vérifier diagnostics et nombre de cycles valides.

Validation: syntaxe Python, migration des 8 archives historiques et génération des 26 figures JPG/PDF Longdress. Pas de test codec WSL/MinkowskiEngine ni EnergiBridge dans cet environnement. Aucun push GitHub effectué.

Les anciennes configurations static restent lisibles et leurs CSV inchangés. Pour les dossiers déjà migrés, renommer static en physic avant de relancer la migration (ou ne pas relancer celle-ci si elle est complète).

## Correction de campagne
`--overwrite` archive les deux dossiers sélectionnés dans archives_experiences/ (hors results), puis démarre un essai neuf. Ne pas combiner avec --resume. Le verrou empêche deux benchmarks de cette version dans le même dépôt. Les commandes de reprise utilisent le Mask Longdress déjà terminé comme point d'entrée des courbes, puis relancent Loot, Redandblack et Soldier. Les anciennes mesures ne sont pas modifiées. Avant acquisition, arrêter les anciens processus, désactiver la veille et synchroniser WSL/Windows. Les mesures invalides restent invalides.
