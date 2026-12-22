"""Fonctions partagées : chargement des données (capteurs, météo, état IFM), Angström, détecteur de feu."""
import numpy as np
import pandas as pd

from ifm import COLONNES_IFM

COLONNES = ["temperature", "pression", "humidite", "co2"]
NOMS_NIVEAUX = {0: "faible", 1: "modéré", 2: "élevé", 3: "très élevé"}

# Variables du détecteur de départ de feu
FEATURES_ANOMALIE = ["d_co2", "d_temp", "d_hum", "co2_ecart"]


# ---------------------------------------------------------------- capteurs (collection mesures)
def preparer(df):
    manquantes = [c for c in COLONNES + ["timestamp"] if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {manquantes}")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    return df


def charger_csv(chemin):
    return preparer(pd.read_csv(chemin))


def charger_mongo(uri, base, id_esp, jours=6):
    """Lit les dernières mesures d'un boîtier dans la collection 'mesures'."""
    from datetime import datetime, timedelta, timezone
    from pymongo import MongoClient

    depuis = datetime.now(timezone.utc) - timedelta(days=jours)
    docs = list(
        MongoClient(uri)[base]["mesures"].find(
            {"idEsp": id_esp, "timestamp": {"$gte": depuis}}, {"_id": 0}
        )
    )
    if not docs:
        raise ValueError(f"Aucune mesure trouvée pour {id_esp}")
    return preparer(pd.DataFrame(docs))


def jours_capteurs(df):
    """Température et humidité de 13 h UTC pour chaque jour (comme à l'entraînement) + indice d'Angström."""
    hor = df[["temperature", "humidite"]].resample("1h").mean().interpolate(limit=6)
    h13 = hor[hor.index.hour == 13].copy()
    h13.index = h13.index.normalize()
    j = h13.rename(columns={"temperature": "temperature_13h", "humidite": "humidite_13h"}).dropna()
    j["indice"] = indice_angstrom(j["humidite_13h"], j["temperature_13h"])
    j["niveau"] = niveau_depuis_indice(j["indice"].values).astype(int)
    return j


# ---------------------------------------------------------------- météo (collection Meteo)
def preparer_meteo(df):
    """Documents du schéma Meteo (observations ET prévisions) -> DataFrame indexé par date.

    Colonnes : nature, pluieMm, ventKmh et, si elles existent, temperatureC et humiditePct
    (nécessaires seulement aux prévisions, pour faire avancer l'IFM sur J+1 à J+3).
    """
    manquantes = [c for c in ["date", "pluieMm", "ventKmh"] if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes météo manquantes : {manquantes}")
    df = df.copy()
    if "nature" not in df.columns:
        df["nature"] = "observation"
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert("UTC").dt.tz_localize(None)
    cols = ["nature", "pluieMm", "ventKmh"] + [c for c in ("temperatureC", "humiditePct") if c in df.columns]
    return df.sort_values("date").drop_duplicates(["nature", "date"]).set_index("date")[cols]


def charger_meteo_csv(chemin):
    return preparer_meteo(pd.read_csv(chemin))


def charger_meteo_mongo(uri, base, zone, collection="meteos", jours=60):
    """Observations des `jours` derniers jours ET prévisions de la zone (ObjectId) ; None s'il n'y en a pas."""
    from datetime import datetime, timedelta, timezone
    from bson import ObjectId
    from pymongo import MongoClient

    depuis = datetime.now(timezone.utc) - timedelta(days=jours)
    docs = list(
        MongoClient(uri)[base][collection].find({"zone": ObjectId(zone), "date": {"$gte": depuis}}, {"_id": 0})
    )
    return preparer_meteo(pd.DataFrame(docs)) if docs else None


def meteo_quotidienne(m):
    """Une ligne par jour : pluie (somme, mm), vent (moyenne, km/h) et, si présents dans les documents,
    température et humidité à 13 h UTC (à défaut, moyenne de la journée)."""
    g = m.resample("1D")
    q = pd.DataFrame({"pluie": g["pluieMm"].sum(min_count=1), "vent": g["ventKmh"].mean()})
    for col, nom in (("temperatureC", "temperature"), ("humiditePct", "humidite")):
        if col in m.columns:
            h13 = m[m.index.hour == 13][col].resample("1D").mean()
            q[nom] = h13.reindex(q.index).fillna(g[col].mean())
    return q


# ---------------------------------------------------------------- état de l'IFM (collection Ifm)
def charger_etat_ifm_mongo(uri, base, zone, collection="ifms"):
    """Dernier état IFM enregistré pour la zone : {date, ffmc, dmc, dc, isi, bui, fwi} ou None."""
    from bson import ObjectId
    from pymongo import MongoClient

    doc = MongoClient(uri)[base][collection].find_one({"zone": ObjectId(zone)}, {"_id": 0}, sort=[("date", -1)])
    if doc is None:
        return None
    date = pd.Timestamp(doc["date"])
    if date.tzinfo is not None:
        date = date.tz_convert("UTC").tz_localize(None)
    return {"date": date.normalize(), **{c: doc.get(c) for c in COLONNES_IFM}}


def etat_climatologique(jour, paquet):
    """(FFMC, DMC, DC) typiques d'un jour de l'année, pour démarrer quand aucun état n'est enregistré."""
    i = min(pd.Timestamp(jour).dayofyear, 365) - 1
    c = paquet["etat_climatologique"]
    return c["ffmc"][i], c["dmc"][i], c["dc"][i]


# ---------------------------------------------------------------- risque
def indice_angstrom(humidite, temperature):
    """Indice d'Angström : plus il est bas, plus le risque d'incendie est élevé."""
    return humidite / 20 + (27 - temperature) / 10


def niveau_depuis_indice(indice):
    """0 faible, 1 modéré, 2 élevé, 3 très élevé."""
    i = np.asarray(indice, dtype=float)
    n = np.select([i <= 1.5, i <= 2.5, i <= 4.0], [3, 2, 1], default=0).astype(float)
    n[np.isnan(i)] = np.nan
    return n


# ---------------------------------------------------------------- départ de feu
def features_anomalie(df):
    pas = df.index.to_series().diff().median().total_seconds() / 60  # minutes
    pas = max(1, int(round(pas)))
    # Grille régulière : les ESP32 envoient avec de la gigue et parfois des trous (<= 3 pas comblés)
    reg = df[COLONNES].resample(f"{pas}min").mean().interpolate(limit=3)
    k = max(1, int(round(30 / pas)))
    f = pd.DataFrame(index=reg.index)
    f["d_co2"] = reg["co2"].diff(k)
    f["d_temp"] = reg["temperature"].diff(k)
    f["d_hum"] = reg["humidite"].diff(k)
    f["co2_ecart"] = reg["co2"] - reg["co2"].rolling(max(3, int(round(120 / pas))), min_periods=3).median()
    return f.dropna(), pas


def alertes_feu(df, iso):
    """Alerte = point aberrant (Isolation Forest) ET hausse de CO2 accompagnée
    d'une hausse de température ou d'une baisse d'humidité."""
    f, pas = features_anomalie(df)
    aberrant = iso.predict(f[FEATURES_ANOMALIE]) == -1
    regle = ((f["d_co2"] > 0) & ((f["d_temp"] > 0.5) | (f["d_hum"] < -3))).values
    return pd.Series(aberrant & regle, index=f.index), pas  # indexé sur la grille régulière
