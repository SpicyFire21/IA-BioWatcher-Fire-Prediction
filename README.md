# BioWatcher : IA de prédiction du risque d'incendie

## Fichiers

| Fichier | Rôle |
|---|---|
| `BioWatcher_dataset_risque.ipynb` | Construit le dataset **réel** (Météo-France + BDIFF) : `data/dataset_risque_<dept>.csv` |
| `entrainer_risque.py` | Entraîne le modèle de risque final (IFM + saison, J+1 à J+3) → `modele_risque_ifm.joblib` |
| `predire.py` | Script appelé par l'API Node, répond en JSON |
| `commun.py` | Chargement (capteurs, météo, état IFM), Angström, détecteur de feu |
| `ifm.py` | Indice Forêt Météo canadien (vérifié sur le cas test de Van Wagner) |
| `entrainer.py` | Entraîne le **détecteur de départ de feu** → `modele_anomalie.joblib` |
| `analyse_risque.py` | Analyse complémentaire (incertitude, cibles, saison) → `resultats_analyse.csv` |
| `generer_donnees.py`, `tester_feu.py` | Données simulées, test d'injection d'un faux feu |

`modele_risque_ifm.joblib` et `modele_anomalie.joblib` doivent être **dans le même dossier que `predire.py`**.

## Les modèles

### 1. Risque d'incendie J+1, J+2, J+3 (`modele_risque_ifm.joblib`)
Une régression logistique par horizon. Entrées : les six indices de l'**Indice Forêt Météo** du jour
(FFMC, DMC, DC, ISI, BUI, FWI) et la saison. Sortie : probabilité d'un feu (>= 0,1 ha) dans le département
au jour J+h. Alerte si la probabilité dépasse le seuil enregistré (réglé pour alerter 20 % des jours).

L'IFM est calculé chaque jour à partir de la température et de l'humidité de **13 h UTC** (capteur),
de la pluie du jour et du vent moyen du jour (collection `Meteo`). Il a une longue mémoire : son état
de la veille est lu dans la collection `Ifm`, et les nouveaux états sont renvoyés par `predire.py`
(`etatIfm`) pour que l'API les enregistre.

**J+2 et J+3** : deux méthodes, indiquées dans `methode`.
- `direct` : prédit à partir de l'IFM du jour (modèle propre à chaque horizon) ;
- `previsions` : si les prévisions Météo-France des jours suivants contiennent température, humidité, vent
  et pluie, l'IFM est avancé avec elles. Non évalué (pas d'historique de prévisions) ; au mieux, aussi bon que J+1.

Évaluation sur 16 ans (Var, station de Hyères), chaque année prédite par un modèle qui ne l'a jamais vue,
alerte sur 20 % des jours (hasard : 20 %) :

| Horizon | Feux captés | Angström seule | Écart [IC 95 %] |
|---|---|---|---|
| J+1 | 49,4 % | 40,2 % | +9,3 [+1,7 ; +15,8] |
| J+2 | 45,0 % | 36,4 % | +8,6 [+1,8 ; +15,1] |
| J+3 | 44,2 % | 34,2 % | +9,9 [+1,6 ; +16,6] |

Sans météo, ou sans le modèle : `predire.py` ne donne que le niveau d'Angström (`modeleRisque: "angstrom"`).

### 2. Départ de feu en cours (`modele_anomalie.joblib`)
IsolationForest + règle sur les variations sur 30 min du CO2, de la température et de l'humidité.
Alerte si point aberrant ET hausse de CO2 accompagnée d'une hausse de température ou d'une baisse d'humidité.
Validé seulement sur des feux **simulés**.

## Utilisation

```bash
pip install -r requirements.txt
python entrainer_risque.py dataset_risque_83.csv   # crée modele_risque_ifm.joblib (3 s)
python generer_donnees.py                          # (optionnel) mesures simulées
python entrainer.py                                # crée modele_anomalie.joblib
python predire.py --csv donnees_simulees.csv --meteo-csv meteo_simulee.csv
python tester_feu.py
python predire.py --esp ESP-01 --zone <idZone>     # MongoDB
python predire.py --esp ESP-01 --zone <idZone> --seuil 0.6   # seuil d'alerte réglé à la main
```

Régénérez `modele_risque_ifm.joblib` avec la version de scikit-learn épinglée dans `requirements.txt`.

## Sortie de `predire.py` (JSON)

```json
{
  "idEsp": "ESP-01", "zone": "665f...", "dateReference": "2026-08-10", "modeleRisque": "ifm",
  "risque": [
    { "horizon": 1, "date": "2026-08-11", "probabiliteFeu": 0.796, "seuilAlerte": 0.633, "alerte": true,  "methode": "direct" },
    { "horizon": 2, "date": "2026-08-12", "probabiliteFeu": 0.952, "seuilAlerte": 0.633, "alerte": true,  "methode": "previsions" },
    { "horizon": 3, "date": "2026-08-13", "probabiliteFeu": 0.959, "seuilAlerte": 0.633, "alerte": true,  "methode": "previsions" }
  ],
  "ifm": { "date": "2026-08-10", "ffmc": 91.2, "dmc": 120.4, "dc": 480.1, "isi": 12.3, "bui": 150.2, "fwi": 40.1 },
  "etatIfm": [ { "date": "2026-08-10", "ffmc": 91.2, "dmc": 120.4, "dc": 480.1, "isi": 12.3, "bui": 150.2, "fwi": 40.1 } ],
  "angstrom": { "indice": 1.2, "niveau": 3, "libelle": "très élevé" },
  "alerteDepartFeu": false,
  "dernieresMesures": { "timestamp": "...", "temperature": 31.2, "humidite": 24, "pression": 1012.3, "co2": 421 },
  "avertissements": []
}
```
`risque` est vide si `modeleRisque` vaut `"angstrom"`. `etatIfm` liste les jours nouvellement calculés (vide si rien
de nouveau). En cas d'erreur : `{ "erreur": "..." }` et code de sortie 1. Lire `avertissements` : démarrage sans état
en base, météo manquante, prévisions incomplètes.

## Ce que l'API Node doit faire

1. Lancer `predire.py --esp <idEsp> --zone <idZone>` (de préférence une fois le soir, jour entier disponible).
2. Enregistrer **chaque élément de `etatIfm`** dans la collection `Ifm` (sinon l'IFM redémarre de valeurs
   typiques à chaque appel) et le résultat dans `detections`.

```js
// schéma à ajouter (collection "ifms")
const IfmSchema = new Schema({
    zone: { type: Schema.Types.ObjectId, ref: "Zone", required: true },
    date: { type: Date, required: true },            // jour UTC
    ffmc: Number, dmc: Number, dc: Number, isi: Number, bui: Number, fwi: Number
}, { versionKey: false });
IfmSchema.index({ zone: 1, date: 1 }, { unique: true });

// enregistrement des états renvoyés par predire.py
for (const e of res.etatIfm) {
    const { date, ...codes } = e;
    await Ifm.updateOne({ zone, date: new Date(date + "T00:00:00Z") }, { $set: codes }, { upsert: true });
}
```

Pour utiliser les prévisions J+2 / J+3, ajouter au schéma `Meteo` deux champs, remplis pour les documents
`prevision` (valeur prévue à 13 h UTC, ou une valeur par jour) :

```js
temperatureC: Number,
humiditePct: Number,
```

Docker : image de l'API avec Python 3, `pip install -r requirements.txt`, et le dossier `ia/` **avec les `.joblib`**.

## Collections attendues

- `mesures` : `{ idEsp, timestamp (Date, UTC), temperature, pression, humidite, co2 }`
- `meteos` (modèle `Meteo`) : `{ zone, nature, date, pluieMm, ventKmh, directionVent, recupereLe }`. Hypothèses à
  vérifier : `pluieMm` est une quantité par enregistrement (sommée par jour) ; `ventKmh` est un vent moyen (le
  modèle a appris sur le vent moyen journalier). L'expiration à 60 jours convient (le modèle n'a pas besoin de plus).
- `ifms` : voir ci-dessus.

## Précautions et limites (à reprendre dans le rapport)

- Le capteur doit fournir une mesure vers **13 h UTC** chaque jour ; horodatages en UTC.
- Le modèle a appris sur le **Var** : pour une autre zone, relancer le notebook puis `entrainer_risque.py` avec le bon département.
- L'étiquette est réelle (BDIFF) mais à l'échelle du **département** : « un feu quelque part », pas « ici ».
- Gain sur Angström réel mais imprécis (+9 points, intervalle de +2 à +16), un seul département. En **été**
  (juin à septembre), aucune méthode ne se distingue de façon significative : une grande partie du score annuel
  vient du contraste été / hiver. Environ 8 alertes sur 10 tombent un jour sans feu.
- Les gros feux (>= 5 ha) sont trop peu nombreux (52 jours) pour être évalués sérieusement.
- Beaucoup de feux sont d'origine humaine : la météo ne donne que la propension.
- Station Météo-France ≠ capteur en forêt (en forêt, plus frais et plus humide) ; le vent moyen du jour remplace le vent de midi.
- La pression et le CO2 ne servent pas au risque : le CO2 sert au détecteur de feu ; la pression n'est pas utilisée.
- Détecteur de CO2 validé seulement sur des feux simulés. Ne chargez que des `.joblib` produits par votre équipe (format pickle).
