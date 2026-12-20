# BioWatcher : IA de prédiction du risque d'incendie

Données utilisées : température, pression, humidité, CO2.

## Contenu

| Fichier | Rôle |
|---|---|
| `commun.py` | Chargement (CSV / MongoDB), indice d'Angström, variables des modèles |
| `generer_donnees.py` | Données **simulées** (3 ans, pas de 10 min) avec feux simulés |
| `entrainer.py` | Entraîne et évalue les deux modèles |
| `predire.py` | Script appelé par l'API Node, répond en JSON |

## Les deux modèles

1. **Risque à J+1** (RandomForest) : température, pression, humidité. Le niveau de risque
   (0 faible à 3 très élevé) est calculé avec l'indice d'Angström `I = H/20 + (27 - T)/10`
   à 13 h. Le modèle prédit le niveau du lendemain à partir de l'état du jour et des tendances
   (variation de pression, températures et humidités des 3 derniers jours).
2. **Départ de feu en cours** (IsolationForest + règle) : variations sur 30 min du CO2, de la
   température et de l'humidité. Alerte si point aberrant ET hausse de CO2 accompagnée d'une
   hausse de température ou d'une baisse d'humidité. Le CO2 seul ne suffit pas (véhicules, passants).

## Utilisation

```bash
pip install -r requirements.txt
python generer_donnees.py                 # ou remplacer donnees_simulees.csv par vos mesures
python entrainer.py donnees_simulees.csv  # crée modele_risque.joblib et modele_anomalie.joblib
python predire.py --csv donnees_simulees.csv
python predire.py --esp ESP-01            # lit MongoDB
```

Format du CSV : `timestamp,temperature,pression,humidite,co2` (+ `feu` optionnel pour évaluer).

## Collection MongoDB `mesures` attendue

`{ idEsp, timestamp (Date), temperature, pression, humidite, co2 }`

## Appel depuis l'API Node

```js
const { execFile } = require('child_process');
execFile('python3', ['predire.py', '--esp', idEsp], { cwd: './ia' }, (err, stdout) => {
  const res = JSON.parse(stdout);       // { risqueDemain, alerteDepartFeu, ... } ou { erreur }
  // -> stocker res dans la collection "detections" via mongoose
});
```

## Limites à écrire dans le rapport

- Les données sont simulées et l'étiquette de risque vient d'une formule, pas d'incendies réels.
- Il faut au moins 4 jours de mesures (dont une vers 13 h) pour prédire.
- Les performances sur données simulées ne garantissent rien sur des mesures réelles.
