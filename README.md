# Prévision de volatilité : LSTM contre modèles simples

**Question.** Un petit LSTM prévoit-il mieux la volatilité des 10 prochaines
minutes que des modèles simples ?

**Réponse.** Mieux que le modèle naïf et que la régression linéaire, oui.
Mieux que LightGBM, non : sur le test, le LSTM obtient 0,284 et LightGBM 0,283.
L'écart est trop petit pour les départager, et LightGBM est plus simple.

## Résultats

La mesure est la RMSPE, une erreur en proportion de la vraie valeur. Plus elle
est basse, mieux c'est.

| Modèle | Validation | **Test** | Erreur médiane (test) |
|---|---|---|---|
| Naïf | 0,4560 | 0,3913 | 17,9 % |
| Régression linéaire | 0,3282 | 0,3040 | 19,3 % |
| LightGBM | 0,2842 | **0,2829** | 17,3 % |
| LSTM (moyenne de 3 graines) | 0,2804 | 0,2844 | 16,8 % |

Les trois graines du LSTM donnent 0,2837, 0,2843 et 0,2852 sur le test.

**Ces écarts sont-ils solides ?** J'ai recalculé l'écart entre modèles sur
1 000 tirages au sort des `time_id` du test (*bootstrap*) :

| RMSPE du modèle moins RMSPE du LSTM | Intervalle à 95 % | Conclusion |
|---|---|---|
| Régression linéaire | de 0,002 à 0,034 | le LSTM est meilleur |
| LightGBM | de -0,023 à 0,014 | on ne peut pas conclure |

### Où les modèles se trompent-ils ?

![RMSPE par action sur le test](results/rmspe_par_action.png)

- **L'action 31 est la plus difficile pour tous les modèles** : 0,50 pour le
  LSTM, contre 0,21 à 0,32 pour les autres actions. Elle reste dans les
  résultats, car la retirer après coup serait un biais de sélection.
- **Le LSTM est meilleur que LightGBM sur 7 actions sur 10**, mais il perd sur
  l'action 31, et la RMSPE punit fort les très grosses erreurs.

![Prévision et vraie valeur sur le test](results/prevision_et_realite.png)

- **Les prévisions sont souvent trop basses** : 65 % des cas pour le LSTM, 68 %
  pour LightGBM. C'est un effet de la RMSPE, qui punit davantage une prévision
  trop haute qu'une prévision trop basse du même facteur.
- **Les très fortes volatilités sont sous-estimées** : la vraie valeur monte
  jusqu'à 0,033, mais LightGBM et le LSTM ne dépassent pas 0,018.

Tous les tableaux sont dans `results/`.

## Méthode

**Données.** 10 actions sur 112, tirées au sort (graine 42) avant tout résultat
et listées dans `configs/config.yaml`. Chaque `time_id` est une fenêtre de
10 minutes de carnet d'ordres ; la cible est la volatilité des 10 minutes
suivantes.

**Découpage par `time_id`** : 70 % train, 15 % validation, 15 % test. Un même
`time_id` n'est jamais dans deux ensembles, même pour deux actions différentes,
car les actions se ressemblent au même moment.

**Modèles**

| Modèle | Ce qu'il utilise |
|---|---|
| Naïf | volatilité future = volatilité des 10 dernières minutes |
| Régression linéaire | volatilité des 600, 300 et 150 dernières secondes, spread moyen |
| LightGBM | les mêmes 4 variables |
| LSTM | 60 pas de 10 secondes, avec la volatilité et le spread de chaque pas |

**Règles communes**

- La régression, LightGBM et le LSTM sont entraînés pour réduire la RMSPE.
- Une prévision ne peut pas descendre sous la plus petite volatilité du train.
- La normalisation du LSTM est calculée sur le train uniquement.
- Les réglages (taille des arbres, nombre d'arbres, meilleure époque du LSTM)
  sont choisis sur la validation.
- Le test n'a servi qu'à la fin, une fois tous les réglages figés.

## Limites

- **Les `time_id` ne sont pas chronologiques.** On ne sait pas si une fenêtre du
  test vient avant ou après celles du train. Ce projet ne montre donc pas qu'on
  saurait prévoir l'avenir en conditions réelles. Deux fenêtres proches dans le
  temps peuvent aussi être dans deux ensembles différents.
- **Ce test n'est pas celui de Kaggle**, qui est caché. Il est découpé dans les
  données d'entraînement du concours : ces scores ne sont pas comparables au
  classement.
- **Seulement 10 actions et un seul découpage.** Un autre tirage donnerait
  d'autres chiffres. L'intervalle ci-dessus ne mesure que le hasard du test, pas
  celui de l'entraînement.
- **Peu de réglages essayés**, pour LightGBM comme pour le LSTM. Un LSTM plus
  travaillé ferait peut-être mieux.
- **Les scores de validation sont un peu optimistes**, puisqu'elle a servi à
  choisir les réglages.

## Installation

Il faut Python 3.12 et [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
```

Les données viennent du concours Kaggle
[Optiver Realized Volatility Prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction).
Elles ne sont pas dans ce repo : il faut un compte Kaggle et accepter les
règles du concours.

```bash
uvx kaggle auth login
uvx kaggle competitions download optiver-realized-volatility-prediction -p data/raw --unzip
```

## Utilisation

```bash
python main.py   # relance tout : vérification, modèles, scores, graphiques
pytest           # lance les tests
```

`python main.py` prend environ 2 minutes sur un processeur à 16 cœurs, sans GPU.
Le notebook `graphiques.ipynb` sert à explorer les erreurs sur la validation ;
il faut lancer `python main.py` avant.

| Dossier ou fichier | Contenu |
|---|---|
| `src/data.py` | lecture et vérification des données, tirage des actions |
| `src/features.py` | WAP, volatilité réalisée, variables et séquences |
| `src/split.py` | découpage par `time_id` |
| `src/models.py`, `src/lstm.py` | les quatre modèles |
| `src/evaluate.py`, `src/analysis.py` | RMSPE, comparaison et analyse des erreurs |
| `src/plots.py` | graphiques |
| `tests/` | tests sur de petites données inventées |
| `results/` | tableaux et graphiques produits par `main.py` |

## Usage de l'IA

J'ai fixé la question, les données, les modèles et les règles d'évaluation.

J'ai codé moi-même trois parties, à partir de signatures, de tests et d'indices
donnés par l'IA :

- le calcul du WAP et de la volatilité réalisée (`compute_wap` et
  `realized_volatility` dans `src/features.py`) ;
- le découpage par `time_id` (`split_time_ids` dans `src/split.py`) ;
- la boucle d'entraînement du LSTM (`train_lstm` dans `src/lstm.py`).

Le reste du code, les tests et ce README ont été écrits avec Claude Code, étape
par étape. La première version de plusieurs fichiers de tests vient
d'Antigravity.
