# Questions d'entretien probables (et réponses techniquement justes)

> Réponses cohérentes avec l'implémentation réelle. Données simulées, prototype indépendant.

## Physique du pneu
**1. Qu'est-ce que la loi d'Archard ?** Le volume usé est proportionnel à la charge normale et à la distance de glissement, inversement proportionnel à la dureté : `V = kFs/H`. Divisé par l'aire de contact, on obtient une profondeur usée. C'est une loi d'usure par glissement, ici utilisée comme approximation.

**2. Pourquoi est-ce insuffisant pour un pneu ?** Le caoutchouc est viscoélastique : abrasion, fatigue, usure thermo-oxydative, dépendance à la température/vitesse, mouillé, vieillissement. Archard n'en capture qu'une partie ; d'où le résidu ML.

**3. D'où viennent vos constantes ?** Elles sont **supposées** (k₀ effectif, duretés effectives, exposants de contact). Je les ai choisies pour un ordre de grandeur plausible (~0,16 mm/1000 km) ; elles ne sont pas validées expérimentalement.

**4. Quels paramètres influencent l'usure dans votre modèle ?** Charge, pression (aire de contact + pénalité de sous-gonflage), glissement (distance de glissement), température du pneu, vitesse, rugosité, gomme. Vérifié par sensibilité : 18/18 contrôles directionnels.

**5. Pourquoi le sous-gonflage augmente-t-il l'usure ?** Surcharge des épaules, aire de contact déformée, échauffement. Dans la vérité simulée, pénalité en puissance 1,5 ; dans le modèle physique, pénalité linéaire. Le balayage reste non parfaitement monotone sous le nominal (14–29 % des pas) — c'est une limite connue.

**6. Pourquoi la charge n'apparaît-elle pas trivialement dans Archard ?** Avec `A = F/p`, `Δh = k·p·s/H` ne dépend plus de F. J'ai donc utilisé une aire en loi de puissance (γ = 0,7) : l'effet de charge passe par l'aire de contact (et, dans la vérité simulée, par le glissement).

## Machine Learning
**7. Pourquoi LightGBM/XGBoost ?** Données tabulaires, interactions non linéaires, mixte numérique/catégoriel, entraînement rapide sur CPU. Le Random Forest et le linéaire servent de repères.

**8. Pourquoi prédire l'incrément plutôt que la vie restante ?** L'incrément est local, additif et physiquement interprétable ; la vie restante est obtenue par intégration/simulation. Cela évite des cibles dérivées du futur.

**9. Quelles métriques et pourquoi ?** MAE, RMSE, R², MedAE en mm (unité physique) ; MAPE seulement si l'usure observée ≥ 0,01 mm (sinon instable). Plus une évaluation au niveau pneu (usure cumulée, vie totale).

**10. Que montre l'importance des variables ?** Importance par gain d'arbres (biaisée vers les variables continues) ; SHAP pour la partie résiduelle. Les explications décrivent le modèle ajusté sur données simulées, pas la physique réelle.

**11. Pourquoi Optuna sur la validation uniquement ?** Pour garder le test intact. J'ai constaté que LightGBM réglé est légèrement moins bon au test (0,0141) que ses paramètres par défaut (0,0134) : léger sur-ajustement à 72 pneus de validation.

**12. L'hybride est-il vraiment meilleur ?** Il a le meilleur RMSE (0,0131 mm) mais l'écart avec XGBoost (0,0136) est de ≈ 4 % ; en CV par groupe ≈ 8 % vs LightGBM. Il est clairement meilleur que la physique et le linéaire. Je ne généraliserais pas sans données réelles.

## Hybride et simulation
**13. Comment fonctionne le modèle hybride ?** `ŷ = max(0, s·ŷ_phys + f_ML(x, ŷ_phys))`, f_ML entraîné sur `y − s·ŷ_phys`. Ce n'est pas une moyenne de deux prédictions.

**14. Pourquoi donner la prédiction physique comme feature ?** Le résidu dépend souvent de l'amplitude de l'usure prévue (erreur multiplicative) ; la feature aide l'arbre à moduler la correction.

**15. Pourquoi calibrer un scalaire ?** La physique brute est biaisée en niveau (−0,0053 mm de biais) ; `s = Σy/Σŷ` (1,11) rend l'usure totale non biaisée sur l'entraînement. Choisi plutôt que les moindres carrés pour ne pas être dominé par la queue sévère.

**16. Que fait l'écrêtage à 0 ?** Contrainte physique (usure ≥ 0). Ici 0 % de prédictions négatives : aucun effet mesuré ; en général, il peut introduire un léger biais positif si beaucoup de résidus sont négatifs.

**17. Comment fonctionne la simulation ?** Boucle fermée : à chaque pas, entrées → physique + résidu → incrément ≥ 0 → profondeur mise à jour (jamais croissante) → contrôle des contraintes → arrêt au seuil configurable (interpolé) ou à l'horizon (extrapolation signalée).

**18. Pourquoi le seuil de remplacement est-il configurable ?** Selon pays, réglementation et usage, il varie ; 1,6 mm est une valeur par défaut, pas une vérité.

**19. Comment gérez-vous l'incertitude ?** Deux outils : intervalle relatif des résidus de validation (couverture test 88,5 % pour 90 %) et ensemble bootstrap par pneus (10 modèles) propagé dans la simulation. Ce sont des dispersions empiriques, pas des bornes garanties ; le bootstrap ne couvre que 27 % des observations bruitées (épistémique seulement).

## Validation
**20. Pourquoi un split par groupe ?** Plusieurs lignes par pneu : un split aléatoire met le même pneu dans train et test. Démonstration : RMSE 0,0114 (aléatoire) vs 0,0141 mm (par véhicule) — ≈ 19 % trop optimiste.

**21. Pourquoi par véhicule et non par tyre_id ?** Deux pneus d'un véhicule partagent un profil ; grouper par véhicule garantit aussi qu'aucun pneu n'est partagé.

**22. Interpolation vs généralisation ?** Interpolation : pneus vus, usage futur (protocole temporel : RMSE 0,0104 mm pour l'hybride). Généralisation : pneus inconnus (0,0131 mm). La seconde est plus dure et plus pertinente pour un nouveau véhicule.

**23. Comment testez-vous la robustesse ?** Bruit d'entrée (5–10 %), features optionnelles manquantes, sous-ensemble sévère, entrées hors distribution. Hybride : 0,0172 (bruit), 0,0172 (manquantes), 0,0276 (sévère) ; physique : 0,0253, 0,0262, 0,0590.

**24. Quelles fuites avez-vous évitées ?** Usure cumulée après le pas, profondeur restante, vie restante, usure vraie/observée : interdites et testées. La calibration du scalaire utilise l'entraînement seul.

**25. Que feriez-vous avec des données réelles ?** Mapping externe + validation des unités ; calibration par gomme ; effets aléatoires par pneu ; contraintes de monotonie ; validation sur campagne indépendante ; intervalles conformes.

**26. Comment prouver que l'hybride est physiquement cohérent ?** Balayages de sensibilité à une variable avec attentes directionnelles ; c'est nécessaire mais pas suffisant (valable autour d'une base, pas partout).

**27. Pourquoi des données synthétiques ?** Pas d'accès à des données réelles ; permet de connaître la vérité, de tester les fuites et la méthode. Limite : pas de preuve de précision réelle.

## Questions à poser à l'interviewer
1. Quelles données (essais banc, flotte, capteurs) sont disponibles pour calibrer l'usure, et avec quelle granularité ?
2. Quelle part de la simulation repose sur des modèles physiques existants et où le ML intervient-il aujourd'hui ?
3. Comment la validation d'un modèle de durée de vie est-elle faite (campagnes, métriques, seuils d'acceptation) ?
4. Comment gérez-vous l'incertitude et les conditions hors domaine dans les décisions de conception ?
5. Quels compromis entre vitesse de simulation et fidélité physique sont attendus ?
6. Comment l'optimisation de simulation (plans d'expériences, métamodèles) est-elle intégrée aux cycles de développement ?
7. Quelle serait la première mission d'un stagiaire sur ce sujet ?
