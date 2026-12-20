# BioWatcher : IA de prédiction du risque d'incendie

Données utilisées : température, pression, humidité, CO2 (capteurs), et pluie / vent (collection `Meteo`).

## Contenu

| Fichier | Rôle |
|---|---|
| `commun.py` | Chargement (CSV / MongoDB), indice d'Angström, variables des modèles |
| `generer_donnees.py` | Données **simulées** (3 ans) : capteurs avec feux simulés, + météo simulée |
| `entrainer.py` | Entraîne et évalue les modèles |
| `predire.py` | Script appelé par l'API Node, répond en JSON |
| `tester_feu.py` | Injecte un faux départ de feu et vérifie que l'alerte se déclenche |

## Les modèles

1. **Risque à J+1** (RandomForest). Le niveau de risque (0 faible à 3 très élevé) est calculé avec
   l'indice d'Angström `I = H/20 + (27 - T)/10` à 13 h. Le modèle prédit le niveau du lendemain à
   partir de l'état du jour et des tendances. Deux versions :
   - `modele_risque.joblib` : capteurs seuls (température, pression, humidité) ;
   - `modele_risque_meteo.joblib` : capteurs + observations de pluie et de vent (pluie du jour,
     pluie sur 3 jours, jours sans pluie, vent max).
   `predire.py` prend la version avec météo si elle est disponible, sinon la version capteurs seuls
   (le JSON indique laquelle dans `modeleRisque`).
2. **Départ de feu en cours** (IsolationForest + règle) : variations sur 30 min du CO2, de la
   température et de l'humidité. Alerte si point aberrant ET hausse de CO2 accompagnée d'une
   hausse de température ou d'une baisse d'humidité. Le CO2 seul ne suffit pas (véhicules, passants).

## Utilisation

```bash
pip install -r requirements.txt
python generer_donnees.py                 # crée donnees_simulees.csv et meteo_simulee.csv
python entrainer.py                       # utilise les deux fichiers ; crée les .joblib
python predire.py --csv donnees_simulees.csv --meteo-csv meteo_simulee.csv
python tester_feu.py
python predire.py --esp ESP-01 --zone <idZone>   # lit MongoDB (zone = ObjectId de la collection Zone)
python predire.py --esp ESP-01                   # MongoDB, sans météo
```

Avec vos propres fichiers : `python entrainer.py mesures.csv meteo.csv`.

Format du CSV de mesures : `timestamp,temperature,pression,humidite,co2` (+ `feu` optionnel).
Format du CSV météo : `date,nature,pluieMm,ventKmh,directionVent` (seules les lignes `observation` servent).

## Collections MongoDB attendues

- `mesures` : `{ idEsp, timestamp (Date), temperature, pression, humidite, co2 }`
- `meteos` (nom par défaut du modèle mongoose `Meteo`, sinon `--col-meteo`) : schéma `Meteo`
  `{ zone, nature, date, pluieMm, ventKmh, directionVent, recupereLe }`.
  La pluie est supposée en mm par enregistrement (elle est sommée par jour), le vent en km/h (maximum du jour).

## Appel depuis l'API Node

```js
const { execFile } = require('child_process');
execFile('python3', ['predire.py', '--esp', idEsp, '--zone', String(idZone)], { cwd: './ia' }, (err, stdout) => {
  const res = JSON.parse(stdout);       // { risqueDemain, alerteDepartFeu, modeleRisque, ... } ou { erreur }
  // -> stocker res dans la collection "detections" via mongoose
});
```

## Limites à écrire dans le rapport

- Les données sont simulées et l'étiquette de risque vient d'une formule, pas d'incendies réels.
- Il faut au moins 4 jours de mesures (dont une vers 13 h) pour prédire.
- Les performances sur données simulées ne garantissent rien sur des mesures réelles.
- L'index d'expiration du schéma `Meteo` supprime les documents après 60 jours : l'entraînement
  avec météo ne peut donc utiliser que 2 mois d'historique, sauf si vous allongez ce délai
  ou exportez les observations avant leur suppression.
