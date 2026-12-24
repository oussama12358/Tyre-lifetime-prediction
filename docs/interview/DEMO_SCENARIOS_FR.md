# Scénarios de démonstration (dashboard → page « Tyre Lifetime Simulator »)

Préparation : `python scripts/generate_data.py && python scripts/train.py && python scripts/evaluate.py` puis `streamlit run app/Home.py`. Les valeurs ci-dessous viennent de l'exécution réelle du modèle hybride-LightGBM (données simulées) ; elles peuvent légèrement varier si vous réentraînez.

## 1. Référence « conduite normale »
Entrées : pneu neuf 8 mm, 4 000 N, 230 kPa (recommandé 230), 80 km/h, 15 °C, style normal, route moyenne, gomme standard, horizon 80 000 km, seuil 1,6 mm.
À observer : courbe de profondeur régulière jusqu'au seuil ; durée restante ≈ 39 400 km ; taux moyen ≈ 0,16 mm/1000 km. Interprétation : un ordre de grandeur plausible *par construction* ; ne pas le présenter comme prédiction réelle.

## 2. Conduite agressive
Même base, style « aggressive ». Durée ≈ 15 100 km (taux ≈ 0,42 mm/1000 km). Observer la forte sensibilité au glissement (l'effet est non linéaire dans la vérité simulée ; la page Sensibilité montre ≈ +650 % de taux sur la plage de glissement).

## 3. Sous-gonflage (−25 %)
Pression 172 kPa pour un recommandé de 230. Durée ≈ 32 000 km. Un avertissement hors domaine apparaît (pression sous les quantiles d'entraînement) : expliquer pourquoi le résultat est moins fiable.

## 4. Chaleur + charge lourde
(a) 38 °C : ≈ 24 900 km. (b) +35 % de charge (5 400 N) : ≈ 30 900 km. Comparer avec le bouton « Compare standard scenarios » (7 scénarios, identiques conditions initiales) et expliquer physiquement : température → gomme plus tendre, charge → pression/aire de contact et glissement.

## 5. Physique seule vs hybride + incertitude
Changer « Wear model » entre `physics_calibrated` et `hybrid_lightgbm` : le scénario normal passe d'environ 33 500 à 39 400 km. Montrer la décomposition (physique + correction ML par pas), puis « Propagate bootstrap ensemble » : fourchette empirique de la vie. Rappeler : dispersion épistémique, pas un intervalle de confiance garanti. Discuter ensuite la page Model Comparison (erreur niveau pneu : ≈ 7 % hybride vs ≈ 15,6 % physique calibrée).
