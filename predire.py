"""Prédiction pour un boîtier : risque d'incendie J+1 à J+3 + alerte départ de feu en cours.

Appelé par l'API Node, affiche un JSON sur stdout.

  python predire.py --esp ESP-01 --zone <idZone>      (MongoDB : capteurs + météo + état IFM de la zone)
  python predire.py --esp ESP-01                      (MongoDB, sans zone : repli sur l'indice d'Angström)
  python predire.py --csv mesures.csv [--meteo-csv meteo.csv]     (test sur fichiers)
  option : --seuil 0.6   remplace le seuil d'alerte enregistré dans le modèle (même valeur pour J+1 à J+3)

Risque (modèle modele_risque_ifm.joblib : Indice Forêt Météo + saison, un modèle par horizon) :
  - l'IFM du jour est calculé à partir de l'état de la veille (collection Ifm, lue directement ; l'API
    enregistre les nouveaux états renvoyés dans "etatIfm") et des mesures du capteur (13 h UTC), de la
    pluie et du vent observés (collection Meteo) ;
  - J+1 à J+3 : probabilité d'un feu dans le département ; si des prévisions Météo-France complètes
    (température, humidité, vent, pluie) existent pour les jours suivants, l'IFM est avancé avec elles
    (méthode "previsions"), sinon J+2 et J+3 sont prédits à partir de l'IFM du jour (méthode "direct") ;
  - sans météo, ou sans le modèle : seul le niveau d'Angström est donné ("modeleRisque": "angstrom").
Départ de feu en cours : modele_anomalie.joblib (voir entrainer.py).

Les .joblib sont cherchés à côté de ce script. Les horodatages des mesures doivent être en UTC
(le modèle utilise la mesure de 13 h UTC) ; lancer de préférence en soirée, jour entier disponible.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

from commun import (NOMS_NIVEAUX, alertes_feu, charger_csv, charger_etat_ifm_mongo, charger_meteo_csv,
                    charger_meteo_mongo, charger_mongo, etat_climatologique, jours_capteurs, meteo_quotidienne)
from ifm import COLONNES_IFM, avancer_ifm

DOSSIER = os.path.dirname(os.path.abspath(__file__))


def chemin(nom):
    return os.path.join(DOSSIER, nom)


def vecteur(codes, jour, features):
    """Une ligne de variables du modèle : les six indices de l'IFM du jour + la saison."""
    v = {c: float(codes[c]) for c in COLONNES_IFM}
    v["jour_sin"] = float(np.sin(2 * np.pi * jour.dayofyear / 365.25))
    v["jour_cos"] = float(np.cos(2 * np.pi * jour.dayofyear / 365.25))
    return pd.DataFrame([v])[features]


def ifm_du_jour(capt, jour_ref, obs_q, stocke, paquet, avert):
    """Retourne (codes IFM du jour de référence, DataFrame des états nouvellement calculés)."""
    if stocke is not None and stocke["date"] == jour_ref and all(stocke.get(c) is not None for c in COLONNES_IFM):
        return {c: stocke[c] for c in COLONNES_IFM}, pd.DataFrame(columns=COLONNES_IFM)

    debut = capt.index.min()
    if stocke is not None and stocke["date"] < jour_ref and stocke["date"] + pd.Timedelta(days=1) >= debut:
        debut = stocke["date"] + pd.Timedelta(days=1)
        etat0 = tuple(stocke[c] for c in ("ffmc", "dmc", "dc"))
    else:
        etat0 = etat_climatologique(debut - pd.Timedelta(days=1), paquet)
        avert.append("Aucun état IFM récent en base : démarrage à partir de valeurs typiques de saison "
                     "(le DC, à longue mémoire, ne sera fiable qu'après quelques semaines).")

    jours = pd.date_range(debut, jour_ref)
    th = capt.reindex(jours)[["temperature_13h", "humidite_13h"]].ffill(limit=3)
    if th.isna().any().any():
        manque = [str(j.date()) for j in th.index[th.isna().any(axis=1)]]
        raise ValueError(f"Mesures de 13 h UTC manquantes pour {manque} (trop de jours sans données).")
    pluie = obs_q["pluie"].reindex(jours)
    vent = obs_q["vent"].reindex(jours)
    if pluie.isna().any():
        avert.append(f"Pluie observée manquante pour {int(pluie.isna().sum())} jour(s) : comptée pour 0 mm.")
        pluie = pluie.fillna(0.0)
    if vent.isna().any():
        dernier = obs_q["vent"].dropna()
        avert.append(f"Vent observé manquant pour {int(vent.isna().sum())} jour(s) : dernière valeur connue utilisée.")
        vent = vent.fillna(dernier.iloc[-1] if len(dernier) else 10.0)
    etats = avancer_ifm(etat0, jours, th["temperature_13h"], th["humidite_13h"], vent, pluie)
    return etats.iloc[-1].to_dict(), etats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--meteo-csv")
    p.add_argument("--esp")
    p.add_argument("--zone", help="ObjectId de la zone (collection Zone) : météo et état IFM")
    p.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    p.add_argument("--base", default="biowatcher")
    p.add_argument("--col-meteo", default="meteos", help="nom de la collection du schéma Meteo")
    p.add_argument("--col-ifm", default="ifms", help="nom de la collection du schéma Ifm")
    p.add_argument("--seuil", type=float, help="seuil d'alerte (0 à 1), remplace celui du modèle")
    a = p.parse_args()
    avert = []

    try:
        if a.csv:
            df = charger_csv(a.csv)
        elif a.esp:
            df = charger_mongo(a.mongo_uri, a.base, a.esp)
        else:
            raise ValueError("Indiquer --csv ou --esp")
        df = df[df.index >= df.index.max() - pd.Timedelta(days=6)]  # 6 derniers jours suffisent

        meteo, stocke = None, None
        if a.meteo_csv:
            meteo = charger_meteo_csv(a.meteo_csv)
        elif a.zone:
            meteo = charger_meteo_mongo(a.mongo_uri, a.base, a.zone, a.col_meteo)
            stocke = charger_etat_ifm_mongo(a.mongo_uri, a.base, a.zone, a.col_ifm)
        if a.esp and not a.zone:
            avert.append("Pas de zone indiquée : ni météo ni état IFM, repli sur l'indice d'Angström.")

        capt = jours_capteurs(df)
        if capt.empty:
            raise ValueError("Pas assez de mesures (il faut au moins une mesure vers 13 h UTC)")
        jour_ref = capt.index.max()
        ang = capt.loc[jour_ref]

        # --- risque J+1 à J+3
        modele, risque, ifm_ref, etats = "angstrom", [], None, pd.DataFrame(columns=COLONNES_IFM)
        obs = meteo[meteo["nature"] == "observation"] if meteo is not None else None
        if not os.path.exists(chemin("modele_risque_ifm.joblib")):
            avert.append("modele_risque_ifm.joblib introuvable : repli sur l'indice d'Angström.")
        elif obs is None or obs.empty:
            avert.append("Aucune observation météo : repli sur l'indice d'Angström.")
        else:
            paquet = joblib.load(chemin("modele_risque_ifm.joblib"))
            feats = paquet["features"]
            ifm_ref, etats = ifm_du_jour(capt, jour_ref, meteo_quotidienne(obs), stocke, paquet, avert)
            modele = "ifm"

            def seuil_de(h):
                return a.seuil if a.seuil is not None else paquet["seuils"][h]

            def entree(h, proba, methode, jour):
                s = seuil_de(h)
                return {"horizon": h, "date": str(jour.date()), "probabiliteFeu": round(proba, 3),
                        "seuilAlerte": round(s, 3), "alerte": bool(proba >= s), "methode": methode}

            X = vecteur(ifm_ref, jour_ref, feats)
            for h in paquet["horizons"]:
                proba = float(paquet["modeles"][h].predict_proba(X)[0, 1])
                risque.append(entree(h, proba, "direct", jour_ref + pd.Timedelta(days=h)))

            # prévisions Météo-France complètes : on avance l'IFM jusqu'à J+1, J+2 (modèle J+1 appliqué à chaque étape)
            prev = meteo[meteo["nature"] == "prevision"]
            prev_q = meteo_quotidienne(prev) if not prev.empty else None
            requis = ["temperature", "humidite", "vent", "pluie"]
            if prev_q is not None and all(c in prev_q.columns for c in requis):
                codes, utilises = ifm_ref, 0
                for k in (1, 2):
                    jour_k = jour_ref + pd.Timedelta(days=k)
                    if jour_k not in prev_q.index or prev_q.loc[jour_k, requis].isna().any():
                        break
                    r = prev_q.loc[jour_k]
                    codes = avancer_ifm((codes["ffmc"], codes["dmc"], codes["dc"]), [jour_k], [r["temperature"]],
                                        [r["humidite"]], [r["vent"]], [r["pluie"]]).iloc[-1].to_dict()
                    proba = float(paquet["modeles"][1].predict_proba(vecteur(codes, jour_k, feats))[0, 1])
                    risque[k] = entree(k + 1, proba, "previsions", jour_k + pd.Timedelta(days=1))
                    utilises += 1
                if utilises < 2:
                    avert.append(f"Prévisions complètes (température, humidité, vent, pluie) disponibles pour {utilises} "
                                 "jour(s) seulement sur 2 : les horizons suivants sont prédits sans elles.")
            elif prev_q is not None:
                avert.append("Prévisions présentes sans temperatureC / humiditePct : J+2 et J+3 prédits sans elles.")

        # --- départ de feu en cours (3 dernières mesures)
        iso = joblib.load(chemin("modele_anomalie.joblib"))
        al, _ = alertes_feu(df, iso)
        derniere = df.iloc[-1]

        res = {
            "idEsp": a.esp,
            "zone": a.zone,
            "dateReference": str(jour_ref.date()),
            "modeleRisque": modele,
            "risque": risque,
            "ifm": None if ifm_ref is None else
                   {"date": str(jour_ref.date()), **{c: round(float(ifm_ref[c]), 3) for c in COLONNES_IFM}},
            "etatIfm": [{"date": str(j.date()), **{c: round(float(r[c]), 3) for c in COLONNES_IFM}}
                        for j, r in etats.iterrows()],
            "angstrom": {"indice": round(float(ang["indice"]), 2), "niveau": int(ang["niveau"]),
                         "libelle": NOMS_NIVEAUX[int(ang["niveau"])]},
            "alerteDepartFeu": bool(al.iloc[-3:].any()),
            "dernieresMesures": {
                "timestamp": str(df.index[-1]),
                "temperature": float(derniere["temperature"]),
                "humidite": float(derniere["humidite"]),
                "pression": float(derniere["pression"]),
                "co2": float(derniere["co2"]),
            },
            "avertissements": avert,
        }
        print(json.dumps(res, ensure_ascii=True))
    except Exception as e:  # l'API Node lit l'erreur sur stdout
        print(json.dumps({"erreur": str(e)}, ensure_ascii=True))
        sys.exit(1)


if __name__ == "__main__":
    main()
