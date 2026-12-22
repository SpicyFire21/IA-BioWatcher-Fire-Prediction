"""Prédiction pour un boîtier : risque d'incendie demain + alerte départ de feu en cours.

Appelé par l'API Node, affiche un JSON sur stdout.

  python predire.py --esp ESP-01 --zone <idZone>      (MongoDB : capteurs + météo de la zone)
  python predire.py --esp ESP-01                      (MongoDB, sans météo : repli sur l'indice d'Angström)
  python predire.py --csv donnees.csv [--meteo-csv meteo.csv]   (test sur fichiers)

Risque demain :
  - modèle réel (modele_risque_reel.joblib, entraîné par le notebook sur Météo-France + BDIFF) :
    probabilité d'un feu demain dans le département et alerte si probabilité >= seuil ;
  - sans météo (ou météo insuffisante) : seul le niveau d'Angström est donné (pas de probabilité).
Départ de feu en cours : modele_anomalie.joblib (voir entrainer.py).

Les .joblib sont cherchés à côté de ce script. Les horodatages des mesures doivent être en UTC
(le modèle utilise la mesure de 13 h UTC) ; lancer de préférence en soirée, jour entier disponible.
"""
import argparse
import json
import os
import sys

import joblib
import pandas as pd

from commun import (NOMS_NIVEAUX, alertes_feu, charger_csv, charger_meteo_csv, charger_meteo_mongo,
                    charger_mongo, construire_jours, variables_meteo_reel)

DOSSIER = os.path.dirname(os.path.abspath(__file__))


def chemin(nom):
    return os.path.join(DOSSIER, nom)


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

        # --- risque demain
        jours = construire_jours(df, avec_cible=False)  # variables issues des capteurs
        if jours.empty:
            raise ValueError("Pas assez de mesures (il faut au moins 4 jours dont une mesure vers 13 h UTC)")

        modele_utilise, proba, seuil, alerte = "angstrom", None, None, None
        ligne = jours.iloc[[-1]]
        if meteo is not None and os.path.exists(chemin("modele_risque_reel.joblib")):
            paquet = joblib.load(chemin("modele_risque_reel.joblib"))
            complet = jours.join(variables_meteo_reel(meteo)).dropna(subset=paquet["features"])
            if not complet.empty:
                ligne = complet.iloc[[-1]]
                proba = float(paquet["modele"].predict_proba(ligne[paquet["features"]])[0, 1])
                seuil = float(paquet["seuil"])
                alerte = proba >= seuil
                modele_utilise = "reel"

        niveau = int(ligne["niveau"].iloc[0])
        jour_ref = ligne.index[0]

        # --- départ de feu en cours (3 dernières mesures)
        iso = joblib.load(chemin("modele_anomalie.joblib"))
        al, _ = alertes_feu(df, iso)
        derniere = df.iloc[-1]

        res = {
            "idEsp": a.esp,
            "dateReference": str(jour_ref.date()),
            "datePrevision": str((jour_ref + pd.Timedelta(days=1)).date()),
            "modeleRisque": modele_utilise,
            "risqueDemain": {
                "probabiliteFeu": None if proba is None else round(proba, 3),
                "seuilAlerte": None if seuil is None else round(seuil, 3),
                "alerte": alerte,
                "niveauAngstrom": niveau,
                "libelleAngstrom": NOMS_NIVEAUX[niveau],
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
