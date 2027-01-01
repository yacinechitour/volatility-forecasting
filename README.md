# Prévision de volatilité : LSTM contre modèles simples

**Question.** Un petit LSTM prévoit-il mieux la volatilité des 10 prochaines
minutes que des modèles simples ?

Projet en cours : les résultats seront ajoutés une fois calculés.

## Installation

Il faut Python 3.12 et [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
```

## Données

Les données viennent du concours Kaggle
[Optiver Realized Volatility Prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction).
Elles ne sont pas dans ce repo : il faut un compte Kaggle et accepter les
règles du concours.

```bash
uvx kaggle auth login
uvx kaggle competitions download optiver-realized-volatility-prediction -p data/raw --unzip
```

Le projet utilise 10 actions sur 112, tirées au sort (graine 42) avant tout
résultat et listées dans `configs/config.yaml`.

## Utilisation

```bash
python main.py   # relance tout : vérification, variables, modèles, scores
pytest           # lance les tests
```

`python main.py` prend environ 2 minutes sur un processeur à 16 cœurs, sans GPU.
Le LSTM est entraîné avec 3 graines aléatoires ; son score est la moyenne des trois.
Les graphiques utilisent la première graine.

Le notebook `graphiques.ipynb` affiche les graphiques des erreurs. Il lit les
prévisions créées par `python main.py` : lance cette commande d'abord.
