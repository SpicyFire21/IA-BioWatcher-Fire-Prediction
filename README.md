# BioWatcher : IA de prédiction du risque d'incendie

## Vue d'ensemble

| Élément | Rôle |
|---|---|
| `BioWatcher_dataset_risque.ipynb` | Construit le dataset **réel** (Météo-France + BDIFF) et entraîne le modèle de risque → `modele_risque_reel.joblib` |
| `predire.py` | Script appelé par l'API Node, répond en JSON |
| `commun.py` | Chargement (CSV / MongoDB), variables des modèles |
| `entrainer.py` | Entraîne le **détecteur de départ de feu** (`modele_anomalie.joblib`) |
| `generer_donnees.py`, `tester_feu.py` | Données simulées et test d'injection d'un faux feu |

Fichiers à placer **dans le même dossier que `predire.py`** (le script les cherche à côté de lui) :
`modele_risque_reel.joblib` et `modele_anomalie.joblib`.

## Les deux modèles

1. **Risque d'incendie demain** (`modele_risque_reel.joblib`) : régression logistique entraînée sur
   16 années réelles (Var, station de Hyères, feux de la BDIFF). Elle donne la **probabilité d'un feu
   demain dans le département** ; l'alerte se déclenche au-dessus du `seuil` enregistré dans le modèle
   (réglé pour alerter 20 % des jours). Évaluation année par année : 46 % des jours à feu sont captés
   avec 20 % de jours en alerte, contre 40 % pour l'indice d'Angström seul et 20 % pour le hasard.
   Variables : mesures du capteur (13 h UTC, min/max du jour, tendances, Angström, saison) **et**
   pluie / vent venant de la collection `Meteo`.
   Sans météo, `predire.py` ne donne que le niveau d'Angström (`modeleRisque: "angstrom"`).
2. **Départ de feu en cours** (`modele_anomalie.joblib`, IsolationForest + règle) : variations sur 30 min
   du CO2, de la température et de l'humidité. Entraîné sur vos mesures (ou des mesures simulées).
   Validé seulement sur des feux **simulés**.

> `entrainer.py` contient encore une section A (risque sur données simulées). Elle est **obsolète** :
> l'étiquette y vient de la formule d'Angström elle-même. Utilisez le notebook pour le risque ;
> seule la section B (détecteur de CO2) sert.

## Utilisation

```bash
pip install -r requirements.txt     # scikit-learn est épinglé : le modèle a été enregistré avec cette version
python generer_donnees.py           # (optionnel) données simulées pour tester
python entrainer.py                 # crée modele_anomalie.joblib
python predire.py --csv donnees_simulees.csv --meteo-csv meteo_simulee.csv
python tester_feu.py
python predire.py --esp ESP-01 --zone <idZone>   # lit MongoDB : mesures + météo de la zone
```

## Sortie de `predire.py` (JSON)

```json
{
  "idEsp": "ESP-01",
  "dateReference": "2026-12-21",
  "datePrevision": "2026-12-22",
  "modeleRisque": "reel",
  "risqueDemain": {
    "probabiliteFeu": 0.052, "seuilAlerte": 0.647, "alerte": false,
    "niveauAngstrom": 0, "libelleAngstrom": "faible"
  },
  "indiceAngstromAujourdhui": 6.78,
  "alerteDepartFeu": false,
  "dernieresMesures": { "timestamp": "...", "temperature": 3.4, "humidite": 100, "pression": 1009.3, "co2": 442 }
}
```

`probabiliteFeu`, `seuilAlerte` et `alerte` valent `null` si `modeleRisque` est `"angstrom"`.
En cas d'erreur : `{ "erreur": "..." }` et code de sortie 1.

## Collections MongoDB attendues

- `mesures` : `{ idEsp, timestamp (Date, UTC), temperature, pression, humidite, co2 }`
- `meteos` (nom par défaut du modèle `Meteo`, sinon `--col-meteo`) :
  `{ zone, nature, date, pluieMm, ventKmh, directionVent, recupereLe }`. Seules les `observation` servent.
  **Hypothèses à vérifier** : `pluieMm` est une quantité par enregistrement (elle est sommée par jour) ;
  `ventKmh` est converti en m/s (le modèle a appris en m/s) ; le vent max du jour est le plus grand `ventKmh`
  (le modèle a appris avec les rafales, ce sera donc une approximation).
- L'index d'expiration de `Meteo` (60 jours) suffit pour `pluie_30j` et `sans_pluie_j` (plafonné à 60).

## Appel depuis l'API Node

```js
const { execFile } = require('child_process');
execFile('python3', ['predire.py', '--esp', idEsp, '--zone', String(idZone)], { cwd: './ia' }, (err, stdout) => {
  const res = JSON.parse(stdout);   // { risqueDemain, alerteDepartFeu, modeleRisque, ... } ou { erreur }
  // -> stocker res dans la collection "detections" via mongoose
});
```

Dockerfile de l'API : installer Python 3 et `pip install -r requirements.txt`, et copier le dossier `ia/`
**avec les `.joblib`**.

## Précautions d'usage

- Le capteur doit fournir une mesure vers **13 h UTC** chaque jour ; lancer `predire.py` en soirée
  (jour entier disponible), comme à l'entraînement. Il faut au moins 4 jours de mesures.
- Le modèle a appris sur le **Var** : pour une autre zone, relancer le notebook avec le bon `DEPT`.
- Ne chargez que des `.joblib` produits par votre équipe (le format est un pickle).

## Limites à écrire dans le rapport

- L'étiquette est réelle (BDIFF) mais à l'échelle du **département** : « un feu quelque part », pas « ici ».
- Gain modeste : +6 points de feux captés par rapport à Angström, et il vient de la pluie et du vent
  (Météo-France), pas des capteurs ; environ 8 alertes sur 10 tombent un jour sans feu.
- Beaucoup de feux sont d'origine humaine : la météo ne donne que la propension.
- Station Météo-France ≠ capteur en forêt ; un seul département évalué.
- Détecteur de CO2 validé seulement sur des feux simulés, pas sur de vrais feux.
