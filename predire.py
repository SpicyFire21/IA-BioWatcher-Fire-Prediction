"""Prédiction pour un boîtier : risque d'incendie demain + alerte départ de feu en cours.

Appelé par l'API Node, affiche un JSON sur stdout.

  python predire.py --esp ESP-01 --zone <idZone>      (MongoDB, avec la météo de la zone)
  python predire.py --esp ESP-01                      (MongoDB, capteurs seuls)
  python predire.py --csv donnees_simulees.csv [--meteo-csv meteo_simulee.csv]   (test sur fichiers)

Si la météo est absente ou insuffisante, le modèle "capteurs seuls" est utilisé à la place.
"""
import argparse
import json
import os
import sys

import joblib
import pandas as pd

from commun import (NOMS_NIVEAUX, alertes_feu, charger_csv, charger_meteo_csv, charger_meteo_mongo,
                    charger_mongo, construire_jours)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--meteo-csv")
    p.add_argument("--esp")
    p.add_argument("--zone", help="ObjectId de la zone (collection Zone), pour lire la météo")
    p.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    p.add_argument("--base", default="biowatcher")
    p.add_argument("--col-meteo", default="meteos", help="nom de la collection du schéma Meteo")
    a = p.parse_args()

    try:
        if a.csv:
            df = charger_csv(a.csv)
        elif a.esp:
            df = charger_mongo(a.mongo_uri, a.base, a.esp)
        else:
            raise ValueError("Indiquer --csv ou --esp")
        df = df[df.index >= df.index.max() - pd.Timedelta(days=6)]  # 6 derniers jours suffisent

        meteo = None
        if a.meteo_csv:
            meteo = charger_meteo_csv(a.meteo_csv)
        elif a.zone:
            meteo = charger_meteo_mongo(a.mongo_uri, a.base, a.zone, a.col_meteo)

        # --- risque demain : avec météo si possible, sinon capteurs seuls
        jours, modele_utilise = pd.DataFrame(), "capteurs"
        if meteo is not None and os.path.exists("modele_risque_meteo.joblib"):
            jours = construire_jours(df, avec_cible=False, meteo=meteo)
            if not jours.empty:
                risque = joblib.load("modele_risque_meteo.joblib")
                modele_utilise = "capteurs+meteo"
        if jours.empty:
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
            "modeleRisque": modele_utilise,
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
        print(json.dumps(res, ensure_ascii=True))
    except Exception as e:  # l'API Node lit l'erreur sur stdout
        print(json.dumps({"erreur": str(e)}, ensure_ascii=True))
        sys.exit(1)


if __name__ == "__main__":
    main()
