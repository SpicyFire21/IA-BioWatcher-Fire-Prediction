"""Entraîne les modèles puis les évalue.

  A. Risque d'incendie à J+1 (RandomForest) : capteurs seuls, puis capteurs + météo (pluie, vent)
     si un fichier météo est fourni.
  B. Détecteur de départ de feu (IsolationForest + règle) à partir de CO2, température, humidité.

Usage : python entrainer.py [donnees.csv] [meteo.csv]
(sans argument, utilise donnees_simulees.csv et meteo_simulee.csv s'il existe)
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from commun import (FEATURES_ANOMALIE, FEATURES_METEO, FEATURES_RISQUE, NOMS_NIVEAUX, alertes_feu,
                    charger_csv, charger_meteo_csv, construire_jours, features_anomalie)

chemin = sys.argv[1] if len(sys.argv) > 1 else "donnees_simulees.csv"
if len(sys.argv) > 2:
    chemin_meteo = sys.argv[2]
elif len(sys.argv) <= 1 and os.path.exists("meteo_simulee.csv"):
    chemin_meteo = "meteo_simulee.csv"
else:
    chemin_meteo = None

df = charger_csv(chemin)
meteo = charger_meteo_csv(chemin_meteo) if chemin_meteo else None
print(f"Données : {len(df)} mesures, du {df.index.min()} au {df.index.max()}")
print(f"Météo : {len(meteo)} observations ({chemin_meteo})\n" if meteo is not None else "Météo : aucune\n")


def foret():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                  class_weight="balanced", random_state=0)


# ======================================================================= A. RISQUE J+1
print("=" * 60, "\nA. PRÉDICTION DU RISQUE À J+1\n" + "=" * 60)
variantes = {"Random Forest (capteurs)": FEATURES_RISQUE}
if meteo is not None:
    jours = construire_jours(df, meteo=meteo)  # mêmes jours pour comparer équitablement
    variantes["Random Forest (capteurs + météo)"] = FEATURES_RISQUE + FEATURES_METEO
else:
    jours = construire_jours(df)

coupure = int(len(jours) * 0.8)  # découpage TEMPOREL : passé -> entraînement, futur -> test
tr, te = jours.iloc[:coupure], jours.iloc[coupure:]
print(f"{len(tr)} jours d'entraînement, {len(te)} jours de test\n")

y = te["cible"].astype(int)
base = te["niveau"].astype(int)  # baseline : "demain = aujourd'hui"
print(f"{'':36}{'accuracy':>10}{'F1 macro':>10}")
print(f"{'Baseline persistance':36}{accuracy_score(y, base):>10.3f}{f1_score(y, base, average='macro'):>10.3f}")
resultats = {}
for nom, feats in variantes.items():
    m = foret().fit(tr[feats], tr["cible"].astype(int))
    pred = m.predict(te[feats])
    resultats[nom] = (m, pred, feats)
    print(f"{nom:36}{accuracy_score(y, pred):>10.3f}{f1_score(y, pred, average='macro'):>10.3f}")
print()

nom_final = list(variantes)[-1]
m, pred, feats = resultats[nom_final]
print(f"Détail : {nom_final}")
print(classification_report(y, pred, zero_division=0,
                            labels=sorted(NOMS_NIVEAUX),
                            target_names=[NOMS_NIVEAUX[i] for i in sorted(NOMS_NIVEAUX)]))
print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
print(confusion_matrix(y, pred, labels=sorted(NOMS_NIVEAUX)), "\n")
importances = pd.Series(m.feature_importances_, feats).sort_values(ascending=False)
print("Variables les plus utiles :\n", importances.head(5).round(3).to_string(), "\n")

# Modèles livrés, réentraînés sur toutes les données
jours_base = construire_jours(df)
joblib.dump({"modele": foret().fit(jours_base[FEATURES_RISQUE], jours_base["cible"].astype(int)),
             "features": FEATURES_RISQUE}, "modele_risque.joblib")
if meteo is not None:
    f_m = FEATURES_RISQUE + FEATURES_METEO
    joblib.dump({"modele": foret().fit(jours[f_m], jours["cible"].astype(int)), "features": f_m},
                "modele_risque_meteo.joblib")
    print("Modèles enregistrés : modele_risque.joblib et modele_risque_meteo.joblib\n")
else:
    print("Modèle enregistré : modele_risque.joblib\n")

# ======================================================================= B. DÉPART DE FEU
print("=" * 60, "\nB. DÉTECTION DE DÉPART DE FEU\n" + "=" * 60)
f, pas = features_anomalie(df)
iso = IsolationForest(n_estimators=200, contamination=0.003, random_state=0)
iso.fit(f[FEATURES_ANOMALIE])
joblib.dump(iso, "modele_anomalie.joblib")


def episodes(masque, ecart):
    """Regroupe les points True en épisodes (indices début, fin)."""
    idx = np.flatnonzero(masque)
    if len(idx) == 0:
        return []
    coupures = np.flatnonzero(np.diff(idx) > ecart)
    return list(zip(np.r_[idx[0], idx[coupures + 1]], np.r_[idx[coupures], idx[-1]]))


def evaluer(nom, alertes):
    # Remise sur l'index des mesures (les alertes sont calculées sur une grille régulière)
    alertes = (alertes.astype(float)
               .reindex(df.index, method="nearest", tolerance=pd.Timedelta(minutes=pas))
               .fillna(0).astype(bool))
    if "feu" not in df.columns:
        print(f"{nom} : {len(episodes(alertes.values, 6))} épisodes d'alerte (pas de colonne 'feu' pour évaluer)")
        return
    feu = df["feu"].values.astype(bool)
    tol = max(1, int(round(30 / pas)))
    evts = episodes(feu, 1)
    detectes = sum(alertes.values[d:f_ + 1 + tol].any() for d, f_ in evts)
    eps = episodes(alertes.values, int(round(60 / pas)))
    fausses = sum(not feu[max(0, d - tol):f_ + 1 + tol].any() for d, f_ in eps)
    jours_total = (df.index.max() - df.index.min()).days
    print(f"{nom:34} feux détectés : {detectes}/{len(evts)} ({detectes / max(1, len(evts)):.0%})"
          f"   fausses alertes : {fausses} (~{fausses / jours_total * 30:.1f}/mois)")


k = max(1, int(round(30 / pas)))
seuil_co2 = (df["co2"].diff(k) > 100).fillna(False)  # baseline : simple seuil sur le CO2
evaluer("Seuil CO2 seul (baseline)", seuil_co2)
al, _ = alertes_feu(df, iso)
evaluer("IsolationForest + règle (modèle)", al)
