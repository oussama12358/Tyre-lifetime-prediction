# Prédiction de la durée de vie des pneus — Machine Learning hybride informé par la physique

**Prédiction d'usure, simulation de durée de vie et optimisation de simulation** · 🇬🇧 [English version](README.md)

> ⚠️ **Prototype d'ingénierie indépendant.** Ce n'est **pas** un logiciel Michelin, il n'a **pas** été entraîné sur des données Michelin et ce n'est **pas** un produit officiel Michelin. **Toutes les données sont simulées.** Les constantes physiques sont des valeurs *supposées / de démonstration*, pas des données matériaux validées. Les métriques mesurent la capacité de chaque *méthode* à retrouver un processus simulé connu — pas une précision en conditions réelles.

## 1. Résumé
Pipeline modulaire et reproductible comparant trois approches de prédiction de l'usure de la bande de roulement et de la vie restante :

| | Approche | Dans ce dépôt |
|---|---|---|
| **A** | Physique seule | Loi d'usure de type Archard, paramètres effectifs configurables (+ calibration à 1 scalaire optionnelle) |
| **B** | ML seul | Dummy, Régression linéaire, Random Forest, XGBoost, LightGBM |
| **C** | **Hybride résiduel** | `usure = physique + ML(features, physique)` — un vrai modèle indépendant |

L'ensemble tourne sur un ordinateur portable (1 cœur / 4 Go ont suffi pour les 50 000 lignes), sans identifiants ni service payant.

## 2. Problématique et motivation
La durée de vie d'un pneu dépend de la charge, de la pression, de la température, de la vitesse, du glissement, de la route et de la gomme. La physique pure est interprétable mais simplifiée ; le ML pur est flexible mais peut violer les tendances physiques et mal extrapoler. Question : **l'apprentissage résiduel sur la physique améliore-t-il la précision *et* la cohérence physique ?**

## 3. Objectifs
Estimer l'incrément d'usure, l'usure cumulée, la profondeur restante et la vie restante (km) ; comparer A/B/C sans fuite de données ; optimiser avec Optuna (validation uniquement) ; simuler des durées de vie selon des scénarios ; analyser sensibilité, incertitude et robustesse ; exposer le tout dans un tableau de bord Streamlit.

## 4. Architecture
```mermaid
flowchart LR
  CFG[config/*.yaml] --> GEN[Générateur synthétique<br/>longitudinal + bruit]
  GEN --> VAL[Validation & rapport qualité]
  EXT[CSV externe optionnel<br/>mapping de colonnes] -.-> VAL
  VAL --> SPLIT[Split par groupe véhicule<br/>pneus jamais vus]
  PHYS[Moteur physique<br/>Archard] --> FE[Feature engineering]
  SPLIT --> FE --> ML[Baselines ML]
  FE --> HYB[Modèle hybride résiduel]
  PHYS --> HYB
  OPT[Optuna - validation seule] --> ML
  OPT --> HYB
  ML --> EVAL[Évaluation : métriques, niveau pneu, CV,<br/>temporel, robustesse]
  HYB --> EVAL
  HYB --> SIM[Simulateur de durée de vie<br/>boucle fermée]
  PHYS --> SIM
  SIM --> SENS[Sensibilité / scénarios / incertitude]
  EVAL --> APP[Dashboard Streamlit]
  SENS --> APP
```

## 5. Modèle physique (approximation d'Archard)
En unités SI (`src/physics/archard.py`, paramètres dans `config/physics_parameters.yaml`) :

$$V=\frac{k_{\mathrm{eff}}\,F\,s}{H},\qquad A=A_{\mathrm{ref}}\Big(\tfrac{F}{F_{\mathrm{ref}}}\Big)^{\gamma}\Big(\tfrac{p_{\mathrm{ref}}}{p}\Big)^{\delta},\qquad \Delta h=\frac{V}{A},\qquad s=d\,(\mu_s+\sigma)$$9


`k_eff = k₀·f_T·f_v·f_r·f_p` regroupe les facteurs de température, vitesse, rugosité et sous-gonflage. `F` charge [N], `s` distance de glissement [m], `H` dureté effective [Pa], `A` aire de contact [m²], `σ` taux de glissement. Contraintes imposées et testées : usure ≥ 0, profondeur ∈ [0, profondeur précédente], usure cumulée croissante, stabilité numérique. **Ce n'est pas un modèle tribologique complet** ; toutes les constantes sont signalées comme supposées.

## 6. Baselines ML et hybride résiduel
* Pipeline commun : imputation médiane → (standardisation pour le linéaire) → one-hot → estimateur. La cible est ajustée en µm en interne ; sorties en mm.
* **Hybride** : (1) scalaire `s = Σy/Σŷ_phys` ajusté sur l'entraînement ; (2) prédiction physique calculée à partir des entrées seules ; (3) apprenant entraîné sur `observé − s·physique` avec la prédiction physique comme feature ; (4) `prédiction = max(0, physique + résidu)`. Deux apprenants (LightGBM, XGBoost) ; le **principal** est choisi sur le RMSE de *validation*.

## 7. Données (synthétiques) — avertissement
`python scripts/generate_data.py` crée **50 000 lignes, 479 pneus, 240 véhicules** (graine 42) : trajectoires longitudinales (200–500 km par enregistrement), température saisonnière, fuite lente de pression, variations de charge, bruit de mesure et multiplicateur latent par pneu. Un processus « vérité terrain » caché (glissement non linéaire, effet exponentiel de la température, carrossage, sensibilité thermique du type de pneu, profondeur, humidité, pénalité de gonflage non linéaire) est **plus riche que le modèle physique**. `ground_truth_wear_increment_mm` (sans bruit) est distinct de `observed_wear_increment_mm` (cible bruitée). Documentation : `data/metadata/SYNTHETIC_DATASET_METADATA.md`. **Ne jamais présenter ces données comme réelles ou Michelin.**

Un jeu externe optionnel peut être importé via `config/external_mapping.example.yaml` + `src/data/external.py` (aucun téléchargement, aucun identifiant, mapping explicite, erreurs claires). Aucun jeu externe n'a été utilisé pour les résultats.

## 8. Feature engineering et prévention des fuites
Features : aire de contact, distance de glissement, pression de contact estimée, charge/aire, charge normalisée, écart de pression, indicateur de contrainte thermique, facteur de vitesse, sévérité du glissement, ratio d'usage, profondeur usée, indice de sévérité heuristique (poids documentés, *non validé*), et — pour l'hybride uniquement — la prédiction physique.
* L'état est celui du **début de pas** (kilométrage, profondeur mesurée). Usure cumulée, profondeur restante, vie restante et usure observée/vraie sont des features **interdites** (`features.forbidden`, `assert_no_forbidden`, testé, y compris un test prouvant que la matrice de features ne dépend pas de ces colonnes).
* **Split par `vehicle_id`** (un véhicule possède ses pneus ⇒ ni pneu ni véhicule ne traverse les splits) : 70/15/15 % → 336/72/71 pneus. Un protocole temporel (début de chaque pneu → entraînement, fin → test) est aussi fourni. Interpolation (pneus vus) ≠ généralisation (pneus inconnus).
* Optuna n'utilise que entraînement→validation ; le test n'est jamais touché.

## 9. Optimisation des hyper-paramètres
`python scripts/optimize.py` (Optuna TPE, graine 42, objectif = RMSE de validation en mm) : 20 essais pour XGBoost, LightGBM et les deux hybrides, 6 pour Random Forest. Remarque honnête : le réglage a réduit le RMSE de *validation*, mais le LightGBM réglé est légèrement **moins bon** sur le test que ses paramètres par défaut (0,0141 vs 0,0134 mm) — léger sur-ajustement à la validation (72 pneus).

## 10. Simulation de durée de vie et sensibilité
`src/simulation/engine.py` : boucle itérative fermée (conditions → physique → correction ML → usure hybride → mise à jour de la profondeur → contrôle des contraintes → stockage) jusqu'à l'horizon ou un **seuil de remplacement configurable** (1,6 mm par défaut — *non universel*). Scénarios : normal, agressif, forte température, sous-gonflé, charge lourde, gommes. Entrées hors domaine ⇒ avertissements ; vie au-delà de l'horizon signalée comme extrapolée. Sensibilité à une variable (6 variables sur le domaine d'entraînement) avec vérification des attentes physiques.

## 11. Résultats (exécution réelle ; test = 71 pneus inconnus / 7 753 enregistrements ; données simulées)

| Modèle | MAE [mm] | RMSE [mm] | R² |
|---|---:|---:|---:|
| Dummy (moyenne) | 0,0345 | 0,0512 | −0,007 |
| Physique, paramètres bruts | 0,0130 | 0,0272 | 0,717 |
| Physique calibrée (1 scalaire) | 0,0133 | 0,0247 | 0,767 |
| Régression linéaire | 0,0129 | 0,0213 | 0,826 |
| Random forest | 0,0090 | 0,0148 | 0,916 |
| XGBoost | 0,0081 | 0,0136 | 0,929 |
| LightGBM | 0,0081 | 0,0141 | 0,924 |
| **Hybride (physique + résidu LightGBM)** | **0,0078** | **0,0131** | **0,934** |
| Hybride (physique + résidu XGBoost) | 0,0079 | 0,0132 | 0,933 |

Plancher de bruit (vérité simulée vs cible bruitée) : RMSE 0,0066 mm. **Lecture honnête :** l'hybride a l'erreur la plus faible mais sa marge sur le meilleur ML seul est faible (≈ 4 % vs XGBoost, ≈ 7 % vs LightGBM au test ; ≈ 8 % en CV 5 plis par groupe : 0,01265 ± 0,0012 vs 0,01375 ± 0,0018 mm) ; avec 71 pneus de test, il ne faut pas la sur-interpréter. Les gains nets sont face à la physique seule et au linéaire.

* **Niveau pneu** (accumulation des prédictions par pas, pneus inconnus) : erreur absolue médiane sur la vie totale — hybride-LightGBM 7,3 %, LightGBM 7,0 %, XGBoost 7,5 %, physique calibrée 15,6 % ; erreur moyenne 8,9 / 9,2 / 8,8 / 18,0 %.
* **Protocole temporel** (RMSE) : physique cal. 0,0206 ; linéaire 0,0188 ; LightGBM 0,0115 ; hybride 0,0104 mm.
* **Démonstration de fuite** : un split aléatoire par ligne donne un RMSE LightGBM de 0,0114 mm (479 pneus partagés) contre 0,0141 mm avec le split par groupe — ≈ 19 % trop optimiste.
* **Écrêtage** à 0 : sans effet ici (0 % de prédictions brutes négatives) ; conservé comme contrainte de sécurité.
* **Robustesse** (RMSE hybride / LightGBM / physique) : entrées bruitées 0,0172 / 0,0178 / 0,0253 ; features optionnelles absentes 0,0172 / 0,0177 / 0,0262 ; sous-ensemble sévère 0,0276 / 0,0313 / 0,0590. Hors distribution : 9 avertissements (toutes les lignes signalées), prédictions finies et positives.
* **Sensibilité** : 18/18 contrôles directionnels réussis. Constat : le balayage de pression n'est pas parfaitement monotone sous la valeur nominale pour aucun modèle (14–29 % des pas).
* **Incertitude** : intervalle résiduel à 90 % → couverture test 88,5 % (largeur moyenne 0,033 mm) ; la dispersion bootstrap (10 modèles) ne capture que la variabilité épistémique (27 % des observations bruitées) — **pas** une borne de confiance.
* **Vies simulées** (hybride, pneu neuf 8 mm, 4 000 N, 230 kPa, 80 km/h, 15 °C) : normal ≈ 39 400 km, agressif ≈ 15 100, 38 °C ≈ 24 900, −25 % pression ≈ 32 000, +35 % charge ≈ 30 900, eco ≈ 45 800, sport ≈ 32 400 km — *simulées, pas des prédictions réelles*.

Tableaux complets : [`reports/EVALUATION_REPORT.md`](reports/EVALUATION_REPORT.md).

## 12. Tableau de bord (6 pages)
Vue d'ensemble · Explorateur de données · Comparaison des modèles · Simulateur de durée de vie · Analyse de sensibilité · Documentation technique. Il démarre sans modèle entraîné et affiche alors des instructions (aucun chiffre factice). Toutes les pages ont été exécutées sans exception avec `streamlit.testing.AppTest`.

**Captures d'écran :** le bac à sable de construction n'avait pas de navigateur ; *aucune capture du dashboard n'est incluse* (rien n'a été inventé). Les figures réellement générées sont dans `reports/figures/`. Pour capturer l'application : lancez-la, faites vos captures et placez-les dans `docs/screenshots/`.

## 13. Structure du dépôt
```
app/ (Home.py, pages/, components/)   config/   data/ (synthetic/, metadata/)   src/ (data, features, physics, models, simulation, evaluation, optimization, utils)
scripts/ (generate_data, optimize, train, evaluate, run_simulation)   tests/   notebooks/   artifacts/   reports/   docs/ (METHODOLOGY.md, interview/)
Dockerfile  docker-compose.yml  Makefile  setup_windows.bat  setup.sh
```

## 14. Installation
**Windows :** `setup_windows.bat` (ou `setup_windows.bat fast`), puis `.venv\Scripts\activate` et `streamlit run app\Home.py`.
**Linux/macOS :** `./setup.sh` (ou `./setup.sh fast`) puis `source .venv/bin/activate`.
**Manuel :** `python -m venv .venv && pip install -r requirements.txt` (Python ≥ 3.10 ; développé en 3.12 ; Dockerfile en 3.11).

## 15. Commandes
```bash
python scripts/generate_data.py            # données synthétiques + métadonnées + rapport qualité (≈ 3 s)
python scripts/optimize.py                 # réglage Optuna optionnel (≈ 7 min au total ; --models pour le faire par modèle)
python scripts/train.py                    # entraîne tous les modèles (≈ 100 s)
python scripts/evaluate.py --sections all  # figures, niveau pneu, CV, temporel, fuite, robustesse, sensibilité, scénarios, SHAP
python scripts/run_simulation.py --compare # comparaison de scénarios ; --style aggressive --ambient 30 --pressure 190 --uncertainty
streamlit run app/Home.py                  # dashboard
python -m pytest -q                        # 68 tests
```
Mode développement rapide : `--mode fast` (12 000 lignes, modèles plus petits).

## 16. Cas d'usage
Comparer les styles de conduite ; quantifier le sous-gonflage ; vérifier la cohérence physique d'un hybride ; étudier généralisation vs interpolation ; brancher des données réelles via le mapping externe.

## 17. Hypothèses techniques
Coefficient d'Archard et dureté *effectifs* (non mesurés) ; aire de contact en loi de puissance ; facteur de température linéaire ; plancher de micro-glissement ; estimateur thermique simplifié ; usure par enregistrement de 200–500 km ; un seul seuil de remplacement.

## 18. Limites
Données simulées (générateur de la même famille que la physique ⇒ résultats optimistes) ; pas de constantes matériaux validées ; pas de pluie/aquaplaning, vieillissement, permutation, alignement dynamique ; la variabilité non observable par pneu borne la précision (≈ 7 % d'erreur médiane sur la vie) ; petit test (71 pneus) ; les vies simulées dépendent du pas (≈ 3–8 % plus courtes avec 500 km qu'avec 250 km, l'état est évalué en début de pas) — utiliser des pas ≤ 250 km ; les kilomètres restants ne sont pas des prédictions réelles validées ; les intervalles bootstrap ne sont pas des bornes garanties.

## 19. Améliorations futures
Données flotte/banc réelles ; apprenants contraints par la physique (monotonie, physique différentiable) ; effets latents hiérarchiques par pneu ; intervalles conformes sur la durée de vie ; régression quantile ; calibration bayésienne d'Archard ; thermique/mouillé plus riches.

## 20. Reproductibilité et tests
Graine 42 partout ; copie de la configuration dans `artifacts/config_used.yaml` ; versions dans `artifacts/training_metadata.json`. `python -m pytest -q` → **68 tests réussis**.

## 21. Technologies
Python, NumPy, pandas, scikit-learn, XGBoost, LightGBM, Optuna, SHAP, Streamlit, Plotly, Matplotlib, PyYAML, pytest, Docker.

> **Note sur les artefacts livrés :** le fichier `random_forest.joblib` (42 Mo) est exclu du ZIP pour limiter la taille ; `python scripts/train.py` le recrée (≈ 70 s). Le dashboard et les autres scripts fonctionnent sans lui. Les paramètres Optuna (`artifacts/optuna/best_params.json`) sont inclus : le réentraînement reproduit les résultats.

## 22. Licence et provenance des données
MIT (voir `LICENSE`). Données 100 % synthétiques générées localement. Aucune donnée, aucun code ni information confidentielle de Michelin. Supports d'entretien : `docs/interview/`.
