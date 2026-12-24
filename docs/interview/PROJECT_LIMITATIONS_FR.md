# Limites du projet (honnêtes)

## Données synthétiques
* Tout est simulé : les scores mesurent la récupération d'un processus connu, pas la réalité.
* Le générateur et le modèle physique sont de la même « famille » (Archard + facteurs) ⇒ résultats **optimistes** pour l'hybride et la physique.
* Le bruit (multiplicatif 8 % + additif) et le multiplicateur latent par pneu (σ = 0,10) sont des choix arbitraires.
* 2 pneus par véhicule, profils stationnaires par véhicule : plus simple que la flotte réelle.

## Calibration
* Coefficients d'Archard, duretés, exposants de contact, facteurs : **supposés**, non issus d'essais.
* Un seul scalaire est calibré ; en réel il faudrait calibrer par gomme/dimension/essai (idéalement bayésien).
* Seuil de remplacement 1,6 mm configurable, non universel.

## Risques de généralisation
* Hors domaine d'entraînement (charge, pression, vitesse…) : avertissements, mais les modèles d'arbres extrapolent plat ; la physique extrapole mieux mais est simplifiée.
* Pression : le balayage n'est pas parfaitement monotone sous la valeur nominale pour aucun modèle (14–29 % des pas).
* Test de 71 pneus : l'écart hybride vs XGBoost (≈ 4 %) n'est probablement pas significatif.
* Optuna (72 pneus de validation) : LightGBM réglé légèrement moins bon au test que ses paramètres par défaut.
* Les intervalles bootstrap = variabilité épistémique seulement (27 % de couverture des observations bruitées) ; l'intervalle résiduel (88,5 % de couverture pour 90 % visés) n'est pas une garantie.
* Les kilomètres restants simulés ne sont **pas** validés en conditions réelles.

## Données réelles qui amélioreraient le système
Mesures de profondeur répétées par pneu (historique complet), télémétrie (charge, pression, température, vitesse, glissement, accélérations), cartographie routière, météo, gomme/dimension/âge, rotations/alignement, essais de banc d'usure, retours flotte jusqu'au remplacement. Avec cela : calibration par gomme, effets aléatoires par pneu, validation par campagne d'essai indépendante, intervalles conformes.
