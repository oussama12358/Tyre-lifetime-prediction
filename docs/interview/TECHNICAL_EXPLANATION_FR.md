# Explications techniques

## 1. Loi d'Archard
Volume usé `V = k·F·s/H` (k coefficient sans dimension, F charge normale [N], s distance de glissement [m], H dureté [Pa]) ; unités : N·m/Pa = m³. Profondeur usée `Δh = V/A` avec A l'aire de contact. Dans le projet : `A = A_ref (F/F_ref)^γ (p_ref/p)^δ` (loi de puissance **supposée**), `s = d·(μ_s + σ)` (σ = glissement), et `k_eff = k₀·f_T·f_v·f_r·f_p`. Archard est une loi d'abrasion/adhésion pour contacts glissants ; pour un pneu c'est une **approximation** (pas de fatigue, vieillissement, thermique transitoire, mouillé). Les constantes (k₀ = 9·10⁻⁸, duretés 4,2–5,8 MPa) sont **effectives et supposées**, choisies pour un ordre de grandeur plausible.

## 2. Apprentissage résiduel
`ŷ = s·ŷ_phys(x) + f_ML(x, ŷ_phys)`. Étapes : calibrer `s = Σy/Σŷ_phys` (entraînement seul) ; calculer ŷ_phys à partir des **entrées seules** ; entraîner f_ML sur `y − s·ŷ_phys` ; prédire et écrêter à 0. Avantages : structure physique, extrapolation plus saine que le ML pur, cible résiduelle plus simple. Risques : le résidu hérite de la qualité des données ; un hybride peut quand même violer la physique localement (d'où les contrôles de sensibilité).

## 3. Comparaison physique / ML / hybride (résultats réels, test = 71 pneus inconnus)
| Modèle | RMSE [mm] | R² |
|---|---:|---:|
| Physique brute | 0,0272 | 0,717 |
| Physique calibrée | 0,0247 | 0,767 |
| Linéaire | 0,0213 | 0,826 |
| Random Forest | 0,0148 | 0,916 |
| XGBoost | 0,0136 | 0,929 |
| LightGBM | 0,0141 | 0,924 |
| Hybride (LightGBM) | **0,0131** | **0,934** |

Plancher de bruit : 0,0066 mm. Hybride vs meilleur ML : ≈ 4–7 % au test, ≈ 8 % en CV par groupe — petit, à ne pas sur-vendre. Erreur sur la vie totale (pneus de test) : hybride ≈ 7,3 % (médiane), physique calibrée ≈ 15,6 %. Robustesse : l'hybride dégrade moins que la physique sur le sous-ensemble sévère (0,0276 vs 0,0590 mm).

## 4. Prévention des fuites
* Features = entrées du pas + état de début de pas ; interdites : usure observée/vraie, usure cumulée après le pas, profondeur restante, vie restante (`features.forbidden`, test unitaire).
* Physique : prédiction à partir des entrées ; seul le scalaire de calibration voit la cible, **sur l'entraînement uniquement**.
* Split **par véhicule** (donc par pneu) : aucun pneu de test vu à l'entraînement. Démonstration : split aléatoire ⇒ RMSE 0,0114 vs 0,0141 mm.
* Optuna : entraînement → validation ; le test n'est jamais utilisé (ni pour la sélection de l'hybride principal).

## 5. Simulation de durée de vie
Boucle : état → enregistrement d'entrée (style de conduite → glissement/vitesse ; route → rugosité ; température de pneu estimée) → physique + résidu → incrément ≥ 0 → profondeur mise à jour (0 ≤ h ≤ h précédent) → stockage → arrêt au seuil (interpolé dans le pas) ou à l'horizon (alors extrapolation linéaire **signalée**). Le seuil (1,6 mm) est un paramètre, pas une règle universelle. Avertissements hors domaine d'entraînement ; dispersion bootstrap empirique (non garantie).

## 6. Ce qui n'est PAS fait
Pas de données réelles ; pas de calibration matériau ; pas de thermique dynamique, mouillé, vieillissement ; pas de captures d'écran du dashboard (pas de navigateur dans l'environnement de construction).
