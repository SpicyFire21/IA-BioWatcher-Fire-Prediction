"""Analyse complémentaire du modèle de risque sur le dataset du notebook (dataset_risque_83.csv).

  1. Reproduction : retrouver les chiffres du notebook (évaluation année par année).
  2. Incertitude : intervalle de confiance (bootstrap sur les ANNÉES) sur l'écart avec Angström.
  3. Cibles : feu >= 0,1 ha (notebook), >= 1 ha, >= 5 ha.
  4. Saison : évaluation sur juin-septembre seulement, modèle appris sur toute l'année ou sur l'été.
  5. IFM : l'Indice Forêt Météo (ifm.py) comme référence et comme variables supplémentaires.

Usage : python analyse_risque.py [dataset_risque_83.csv] [--rf]     (--rf : ajoute la reproduction du Random Forest, plus lente)
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ifm import calculer_ifm

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
chemin = next((a for a in sys.argv[1:] if not a.startswith("--")), "dataset_risque_83.csv")
AVEC_RF = "--rf" in sys.argv
rng = np.random.default_rng(0)

d = pd.read_csv(chemin, index_col=0, parse_dates=True).sort_index()

# ------------------------------------------------------------------ variables
BASE = ["temperature_13h", "humidite_13h", "pression_13h", "temperature_max", "humidite_min", "pression_mean",
        "d_pression_24h", "d_tmax", "tmax_3j", "hmin_3j", "niveau", "niveau_veille", "jour_sin", "jour_cos"]
EXTRA = ["pluie_jour", "sans_pluie_j", "pluie_7j", "pluie_30j", "vent_max", "vent_moy"]
IFM = ["ffmc", "dmc", "dc", "isi", "bui", "fwi"]

# IFM : température et humidité de 13 h UTC, pluie du jour, vent moyen du jour (m/s -> km/h).
# Le vent moyen sur 24 h sous-estime le vent de l'après-midi : l'IFM calculé ici est une approximation.
d = d.join(calculer_ifm(d.index, d["temperature_13h"], d["humidite_13h"], d["vent_moy"] * 3.6, d["pluie_jour"]))
annee = pd.Series(d.index.year, index=d.index)
ete = pd.Series(d.index.month.isin([6, 7, 8, 9]), index=d.index)


def cible(ha):
    """Feu d'au moins `ha` hectares le lendemain (le dernier jour, sans lendemain, est écarté)."""
    return (d["surface_max_ha"] >= ha).astype(float).shift(-1)


assert (cible(0.1).iloc[:-1] == d["cible"].iloc[:-1]).all(), "la cible 0,1 ha ne reproduit pas la colonne 'cible'"


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))


def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=0)


def oof(modele, X, y, ann):
    """Chaque année est prédite par un modèle appris sur toutes les AUTRES années."""
    s = pd.Series(np.nan, index=X.index)
    for a in sorted(ann.unique()):
        m = (ann == a).values
        s[m] = clone(modele).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return s


def captes(y, s, part=0.2):
    y, s = np.asarray(y), np.asarray(s)
    return y[s >= np.quantile(s, 1 - part)].sum() / y.sum()


def diff_ic(y, s, ref, ann, part=0.2, B=2000):
    """Écart de 'feux captés' (s moins ref) et son intervalle à 95 % : on retire les années au hasard."""
    par_annee = [np.flatnonzero((ann == a).values) for a in sorted(ann.unique())]
    y, s, ref = np.asarray(y), np.asarray(s), np.asarray(ref)
    ecarts = []
    for _ in range(B):
        idx = np.concatenate([par_annee[i] for i in rng.integers(0, len(par_annee), len(par_annee))])
        if y[idx].sum() == 0:
            continue
        ecarts.append(captes(y[idx], s[idx], part) - captes(y[idx], ref[idx], part))
    e = np.array(ecarts)
    return captes(y, s, part) - captes(y, ref, part), np.quantile(e, 0.025), np.quantile(e, 0.975), (e > 0).mean()


def evaluer(y, scores, ann, ref="Angström", titre=""):
    lignes = []
    for nom, s in scores.items():
        ligne = {"méthode": nom, "ROC-AUC": roc_auc_score(y, s), "PR-AUC": average_precision_score(y, s),
                 "captés 10 %": captes(y, s, 0.1), "captés 20 %": captes(y, s, 0.2), "captés 30 %": captes(y, s, 0.3)}
        if nom != ref:
            dif, lo, hi, p = diff_ic(y, s, scores[ref], ann)
            ligne.update({"écart vs Angström": dif, "IC95 bas": lo, "IC95 haut": hi, "P(écart>0)": p})
        lignes.append(ligne)
    t = pd.DataFrame(lignes).set_index("méthode")
    print(f"\n{titre}  ({int(y.sum())} jours à feu sur {len(y)} ; hasard : {y.mean():.1%} de jours à feu)")
    print((t * 1).round(3).to_string())
    return t


def jeu(cible_ha, masque=None):
    y = cible(cible_ha)
    ok = y.notna() if masque is None else (y.notna() & masque)
    return d[ok], y[ok].astype(int), annee[ok]


resultats = {}

# ------------------------------------------------------------------ 1. reproduction du notebook
print("=" * 78, "\n1. REPRODUCTION DU NOTEBOOK (feu >= 0,1 ha, toute l'année)\n" + "=" * 78)
D, y, ann = jeu(0.1)
sc = {"Angström": -D["indice"]}
sc["Rég. logistique (base)"] = oof(lr(), D[BASE], y, ann)
sc["Rég. logistique (+ pluie/vent)"] = oof(lr(), D[BASE + EXTRA], y, ann)
if AVEC_RF:
    sc["Random Forest (base)"] = oof(rf(), D[BASE], y, ann)
    sc["Random Forest (+ pluie/vent)"] = oof(rf(), D[BASE + EXTRA], y, ann)
notebook = {"Angström": 0.402, "Rég. logistique (base)": 0.389, "Rég. logistique (+ pluie/vent)": 0.464,
            "Random Forest (base)": 0.377, "Random Forest (+ pluie/vent)": 0.446}
print(f"{'méthode':34}{'ici (captés 20 %)':>20}{'notebook':>12}")
for nom, s in sc.items():
    print(f"{nom:34}{captes(y, s):>20.3f}{notebook[nom]:>12.3f}")

# ------------------------------------------------------------------ 2-3. incertitude et cibles
print("\n" + "=" * 78, "\n2-3. INCERTITUDE ET CIBLES (toute l'année)\n" + "=" * 78)
for ha in (0.1, 1, 5):
    D, y, ann = jeu(ha)
    sc = {"Angström": -D["indice"], "IFM seul": D["fwi"]}
    sc["Rég. log. actuelle (base + pluie/vent)"] = oof(lr(), D[BASE + EXTRA], y, ann)
    sc["Rég. log. actuelle + IFM"] = oof(lr(), D[BASE + EXTRA + IFM], y, ann)
    sc["Rég. log. IFM + saison (sans Angström)"] = oof(lr(), D[IFM + ["jour_sin", "jour_cos"]], y, ann)
    resultats[f"{ha} ha"] = evaluer(y, sc, ann, titre=f"CIBLE : feu >= {ha} ha demain")

# ------------------------------------------------------------------ 4. saison juin-septembre
print("\n" + "=" * 78, "\n4. SAISON : ÉVALUATION SUR JUIN-SEPTEMBRE SEULEMENT\n" + "=" * 78)
for ha in (0.1, 1):
    D, y, ann = jeu(ha)
    m = ete.loc[D.index].values
    sc_all = {"Angström": -D["indice"], "IFM seul": D["fwi"],
              "Rég. log. actuelle (appris toute l'année)": oof(lr(), D[BASE + EXTRA], y, ann),
              "Rég. log. actuelle + IFM (appris toute l'année)": oof(lr(), D[BASE + EXTRA + IFM], y, ann)}
    De, ye, anne = D[m], y[m], ann[m]
    sc = {k: v[m] for k, v in sc_all.items()}
    sc["Rég. log. actuelle (appris l'été seulement)"] = oof(lr(), De[BASE + EXTRA], ye, anne)
    sc["Rég. log. actuelle + IFM (appris l'été seulement)"] = oof(lr(), De[BASE + EXTRA + IFM], ye, anne)
    resultats[f"été {ha} ha"] = evaluer(ye, sc, anne, titre=f"ÉTÉ (juin-sept.), CIBLE : feu >= {ha} ha demain")

pd.concat(resultats, names=["cible", "méthode"]).round(4).to_csv("resultats_analyse.csv")
print("\nRésultats enregistrés dans resultats_analyse.csv")
