"""Prédiction pour un boîtier : risque d'incendie demain + alerte départ de feu en cours.

Appelé par l'API Node, affiche un JSON sur stdout.

  python predire.py --esp ESP-01                      (lit MongoDB)
  python predire.py --csv donnees_simulees.csv        (lit un CSV, pour tester)
"""
import argparse
import json
import sys

import joblib
import pandas as pd

from commun import (NOMS_NIVEAUX, alertes_feu, charger_csv, charger_mongo, construire_jours)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--esp")
    p.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    p.add_argument("--base", default="biowatcher")
    a = p.parse_args()

    try:
        if a.csv:
            df = charger_csv(a.csv)
        elif a.esp:
            df = charger_mongo(a.mongo_uri, a.base, a.esp)
        else:
            raise ValueError("Indiquer --csv ou --esp")
        df = df[df.index >= df.index.max() - pd.Timedelta(days=6)]  # 6 derniers jours suffisent

        # --- risque demain
        risque = joblib.load("modele_risque.joblib")
        jours = construire_jours(df, avec_cible=False)
        if jours.empty:
            raise ValueError("Pas assez de mesures (il faut au moins 4 jours dont une mesure vers 13 h)")
        ligne = jours.iloc[[-1]]
        probas = risque["modele"].predict_proba(ligne[risque["features"]])[0]
        classes = [int(c) for c in risque["modele"].classes_]
        niveau = classes[int(probas.argmax())]

        # --- départ de feu en cours (3 dernières mesures)
        iso = joblib.load("modele_anomalie.joblib")
        al, _ = alertes_feu(df, iso)
        derniere = df.iloc[-1]

        res = {
            "idEsp": a.esp,
            "dateReference": str(jours.index[-1].date()),
            "risqueDemain": {
                "niveau": niveau,
                "libelle": NOMS_NIVEAUX[niveau],
                "probabilites": {NOMS_NIVEAUX[c]: round(float(pr), 3) for c, pr in zip(classes, probas)},
            },
            "indiceAngstromAujourdhui": round(float(ligne["indice"].iloc[0]), 2),
            "alerteDepartFeu": bool(al.iloc[-3:].any()),
            "dernieresMesures": {
                "timestamp": str(df.index[-1]),
                "temperature": float(derniere["temperature"]),
                "humidite": float(derniere["humidite"]),
                "pression": float(derniere["pression"]),
                "co2": float(derniere["co2"]),
            },
        }
        print(json.dumps(res, ensure_ascii=False))
    except Exception as e:  # l'API Node lit l'erreur sur stdout
        print(json.dumps({"erreur": str(e)}, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
