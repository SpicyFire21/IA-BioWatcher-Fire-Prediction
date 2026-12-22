"""Entraîne le DÉTECTEUR DE DÉPART DE FEU (IsolationForest + règle) à partir de CO2, température, humidité.

Le modèle de risque (J+1 à J+3) s'entraîne avec entrainer_risque.py.

Usage : python entrainer.py [mesures.csv]      (par défaut donnees_simulees.csv)
Crée modele_anomalie.joblib. Si le CSV contient une colonne 'feu' (0/1, données simulées), le détecteur
est évalué : feux détectés et fausses alertes par mois, comparés à un simple seuil sur le CO2.
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from commun import FEATURES_ANOMALIE, alertes_feu, charger_csv, features_anomalie

chemin = sys.argv[1] if len(sys.argv) > 1 else "donnees_simulees.csv"
df = charger_csv(chemin)
print(f"Données : {len(df)} mesures, du {df.index.min()} au {df.index.max()}\n")

f, pas = features_anomalie(df)
iso = IsolationForest(n_estimators=200, contamination=0.003, random_state=0)
iso.fit(f[FEATURES_ANOMALIE])
joblib.dump(iso, "modele_anomalie.joblib")
print("Modèle enregistré : modele_anomalie.joblib\n")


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
