"""Entraîne le modèle de risque FINAL : Indice Forêt Météo + saison, pour J+1, J+2 et J+3.

Entrée : le dataset jour par jour produit par le notebook BioWatcher_dataset_risque.ipynb
         (data/dataset_risque_<dept>.csv). Colonnes utilisées : temperature_13h, humidite_13h,
         vent_moy (m/s), pluie_jour (mm), surface_max_ha.
Sortie : modele_risque_ifm.joblib (à placer à côté de predire.py).

Usage : python entrainer_risque.py [dataset_risque_83.csv]

Principe : on calcule l'IFM jour par jour (ifm.py), puis une régression logistique par horizon
apprend « feu de >= 0,1 ha dans le département à J+h » à partir de l'IFM du jour et de la saison.
Chaque année est évaluée par un modèle qui ne l'a jamais vue ; l'alerte se déclenche sur les
20 % de jours les plus risqués (seuil calculé sur ces prédictions hors échantillon).
Relancez-le chez vous : le .joblib doit être produit avec la version de scikit-learn du projet.
"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ifm import calculer_ifm

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

HORIZONS = (1, 2, 3)
PART_ALERTE = 0.20           # l'alerte se déclenche sur les 20 % de jours les plus risqués
SURFACE_MIN_HA = 0.1         # un « feu » = au moins cette surface parcourue
FEATURES = ["ffmc", "dmc", "dc", "isi", "bui", "fwi", "jour_sin", "jour_cos"]

chemin = sys.argv[1] if len(sys.argv) > 1 else "dataset_risque_83.csv"
d = pd.read_csv(chemin, index_col=0, parse_dates=True).sort_index()
manquantes = [c for c in ["temperature_13h", "humidite_13h", "vent_moy", "pluie_jour", "surface_max_ha", "indice"]
              if c not in d.columns]
if manquantes:
    raise SystemExit(f"Colonnes absentes du dataset : {manquantes}")
if not (d.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
    raise SystemExit("Le dataset doit contenir des jours consécutifs (l'IFM a besoin d'une série continue).")

# --- IFM : T et H de 13 h UTC, pluie du jour, vent moyen du jour (m/s -> km/h)
d = d.join(calculer_ifm(d.index, d["temperature_13h"], d["humidite_13h"], d["vent_moy"] * 3.6, d["pluie_jour"]))
d["jour_sin"] = np.sin(2 * np.pi * d.index.dayofyear / 365.25)
d["jour_cos"] = np.cos(2 * np.pi * d.index.dayofyear / 365.25)
annee = pd.Series(d.index.year, index=d.index)


def modele():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))


def hors_echantillon(X, y, ann):
    """Chaque année est prédite par un modèle appris sur toutes les AUTRES années."""
    s = pd.Series(np.nan, index=X.index)
    for a in sorted(ann.unique()):
        m = (ann == a).values
        s[m] = clone(modele()).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return s


def captes(y, s, part):
    y, s = np.asarray(y), np.asarray(s)
    return y[s >= np.quantile(s, 1 - part)].sum() / y.sum()


def ecart_ic(y, s, ref, ann, B=2000):
    """Écart de feux captés (s moins ref) à PART_ALERTE, intervalle à 95 % en retirant des années au hasard."""
    rng = np.random.default_rng(0)
    par_annee = [np.flatnonzero((ann == a).values) for a in sorted(ann.unique())]
    y, s, ref = np.asarray(y), np.asarray(s), np.asarray(ref)
    e = []
    for _ in range(B):
        idx = np.concatenate([par_annee[i] for i in rng.integers(0, len(par_annee), len(par_annee))])
        if y[idx].sum():
            e.append(captes(y[idx], s[idx], PART_ALERTE) - captes(y[idx], ref[idx], PART_ALERTE))
    e = np.array(e)
    return captes(y, s, PART_ALERTE) - captes(y, ref, PART_ALERTE), np.quantile(e, 0.025), np.quantile(e, 0.975)


modeles, seuils, evaluation, lignes = {}, {}, {}, []
for h in HORIZONS:
    y_h = (d["surface_max_ha"] >= SURFACE_MIN_HA).astype(float).shift(-h)
    ok = y_h.notna()
    X, y, ann = d.loc[ok, FEATURES], y_h[ok].astype(int), annee[ok]
    s = hors_echantillon(X, y, ann)
    seuils[h] = float(s.quantile(1 - PART_ALERTE))
    modeles[h] = modele().fit(X, y)                       # modèle livré : toutes les années
    ref = -d.loc[ok, "indice"]                            # Angström seule, même jour
    dif, lo, hi = ecart_ic(y, s, ref, ann)
    evaluation[h] = {"ROC-AUC": roc_auc_score(y, s), "PR-AUC": average_precision_score(y, s),
                     "feux captés (20 % des jours)": captes(y, s, PART_ALERTE),
                     "Angström seule": captes(y, ref, PART_ALERTE), "écart": dif, "IC95 bas": lo, "IC95 haut": hi,
                     "jours à feu": int(y.sum()), "jours": int(len(y))}
    lignes.append({"horizon": f"J+{h}", **evaluation[h], "seuil": seuils[h]})

print(f"Dataset : {len(d)} jours, du {d.index.min().date()} au {d.index.max().date()}\n")
print("Évaluation année par année (alerte sur 20 % des jours ; hasard = 20 %) :")
print(pd.DataFrame(lignes).set_index("horizon").round(3).to_string())

# --- état de démarrage : IFM « typique » de chaque jour de l'année (médiane des années, lissée sur 15 jours)
d["jda"] = np.minimum(d.index.dayofyear, 365)
clim = {}
for c in ["ffmc", "dmc", "dc"]:
    med = d.groupby("jda")[c].median().reindex(range(1, 366)).interpolate(limit_direction="both").values
    clim[c] = np.convolve(np.r_[med[-7:], med, med[:7]], np.ones(15) / 15, mode="valid").tolist()

paquet = {
    "modeles": modeles, "seuils": seuils, "features": FEATURES, "horizons": list(HORIZONS),
    "part_alerte": PART_ALERTE, "surface_min_ha": SURFACE_MIN_HA, "etat_climatologique": clim,
    "departement": next((p for p in chemin.replace("\\", "/").split("/")[-1].replace(".csv", "").split("_")[-1:]), None),
    "annees": [int(d.index.year.min()), int(d.index.year.max())], "heure_ref_utc": 13,
    "vent": "moyenne journalière en km/h", "evaluation": evaluation,
}
joblib.dump(paquet, "modele_risque_ifm.joblib")
print("\nSauvegardé -> modele_risque_ifm.joblib")
print("Seuils d'alerte :", {f"J+{h}": round(v, 3) for h, v in seuils.items()})
