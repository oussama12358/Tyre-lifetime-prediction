# Présentation du projet

> Prototype indépendant, données **simulées** — ni logiciel, ni données Michelin. À dire d'emblée.

## Pitch de 2 minutes
« J'ai construit un prototype de prédiction d'usure et de durée de vie de pneu qui compare trois approches : une **physique seule** inspirée de la loi d'Archard, du **ML seul** (régression linéaire, forêt aléatoire, XGBoost, LightGBM) et un **hybride résiduel** où le ML apprend l'écart entre l'usure observée et la prédiction physique.

Comme je n'ai pas de données réelles, j'ai généré un jeu **synthétique longitudinal** de 50 000 enregistrements (479 pneus) avec un processus « vérité » plus riche que mon modèle physique, plus du bruit de mesure — c'est volontaire : la physique a une erreur de modèle structurée que le résidu peut corriger. Je le dis clairement : ces résultats valident la *méthode*, pas une précision réelle.

Le point critique est la validation : plusieurs lignes appartiennent au même pneu, donc je découpe **par véhicule** pour que les pneus de test soient inconnus. Sur 71 pneus de test, l'hybride atteint un RMSE de 0,0131 mm par enregistrement contre 0,0247 mm pour la physique calibrée et 0,0141 mm pour LightGBM seul. Sur la vie totale, l'erreur médiane est d'environ 7 % pour l'hybride contre 15,6 % pour la physique calibrée. La marge sur le meilleur ML seul est modeste, et je la présente comme telle.

Ensuite, un **simulateur itératif** utilise le modèle en boucle fermée pour comparer des scénarios (conduite agressive, chaleur, sous-gonflage, charge, gommes) avec un seuil de remplacement configurable, des avertissements hors domaine et un tableau de bord Streamlit. »

## Présentation technique de 5 minutes
1. **Contexte (30 s)** — Durée de vie = f(charge, pression, température, vitesse, glissement, route, gomme). Objectif : simuler et optimiser. Limites : données simulées.
2. **Physique (60 s)** — `V = k·F·s/H`, `Δh = V/A`, `s = d·(μ + glissement)`, aire de contact en loi de puissance, facteurs de température/vitesse/rugosité/sous-gonflage. Constantes *effectives supposées*, dans `physics_parameters.yaml`. Contraintes : usure ≥ 0, profondeur décroissante, testées unitairement.
3. **Données (45 s)** — Trajectoires par pneu (200–500 km/pas), saison, fuite de pression, bruit de mesure, multiplicateur latent par pneu. Colonne vérité (`ground_truth…`) séparée de la cible bruitée. État de début de pas uniquement.
4. **Hybride (75 s)** — (a) un scalaire de calibration `Σy/Σŷ` sur l'entraînement ; (b) prédiction physique depuis les seules entrées ; (c) LightGBM/XGBoost sur `observé − physique`, avec la prédiction physique comme feature ; (d) `max(0, physique + résidu)`. Ce n'est pas une moyenne de deux prédictions.
5. **Validation (60 s)** — Split par véhicule, CV par groupe, protocole temporel, démonstration de fuite (split aléatoire ≈ 19 % trop optimiste), Optuna sur la validation uniquement, test jamais touché.
6. **Simulation & robustesse (45 s)** — Boucle fermée, seuil configurable, sensibilité (18/18 contrôles directionnels OK), bruit d'entrée, features manquantes, hors-distribution → avertissements.
7. **Honnêteté (15 s)** — Gains nets vs physique/linéaire ; gain hybride vs ML seul faible (4–8 %) ; Optuna a légèrement sur-ajusté la validation ; pas de validation réelle.

## L'approche hybride en une phrase
« La physique fournit la structure et la bonne extrapolation ; le ML apprend ce que la physique simplifiée rate, sans avoir à réapprendre toute la loi d'usure. »
