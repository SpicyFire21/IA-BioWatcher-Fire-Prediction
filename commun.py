"""Fonctions partagées : chargement des données, indice de risque, variables des modèles."""
import numpy as np
import pandas as pd

COLONNES = ["temperature", "pression", "humidite", "co2"]
NOMS_NIVEAUX = {0: "faible", 1: "modéré", 2: "élevé", 3: "très élevé"}

# Variables du modèle de risque (le CO2 n'y figure pas : il sert à la détection de feu)
FEATURES_RISQUE = [
    "temperature_13h", "humidite_13h", "pression_13h",
    "temperature_max", "humidite_min", "pression_mean",
    "d_pression_24h", "d_tmax", "tmax_3j", "hmin_3j",
    "niveau", "niveau_veille", "jour_sin", "jour_cos",
]

# Variables du détecteur de départ de feu
FEATURES_ANOMALIE = ["d_co2", "d_temp", "d_hum", "co2_ecart"]

# Variables météo (observations pluie / vent de la collection Meteo), optionnelles
FEATURES_METEO = ["pluie_jour", "pluie_3j", "jours_sans_pluie", "vent_max_jour"]


# ---------------------------------------------------------------- chargement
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


# ---------------------------------------------------------------- météo (collection Meteo)
def preparer_meteo(df):
    """Observations Météo-France : colonnes date, pluieMm, ventKmh (+ nature si présente)."""
    manquantes = [c for c in ["date", "pluieMm", "ventKmh"] if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes météo manquantes : {manquantes}")
    df = df.copy()
    if "nature" in df.columns:
        df = df[df["nature"] == "observation"]  # les prévisions ne servent pas à l'entraînement
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert("UTC").dt.tz_localize(None)
    return df.sort_values("date").drop_duplicates("date").set_index("date")[["pluieMm", "ventKmh"]]


def charger_meteo_csv(chemin):
    return preparer_meteo(pd.read_csv(chemin))


def charger_meteo_mongo(uri, base, zone, collection="meteos", jours=60):
    """Observations de la zone (ObjectId) sur les derniers jours ; None s'il n'y en a pas."""
    from datetime import datetime, timedelta, timezone
    from bson import ObjectId
    from pymongo import MongoClient

    depuis = datetime.now(timezone.utc) - timedelta(days=jours)
    docs = list(
        MongoClient(uri)[base][collection].find(
            {"zone": ObjectId(zone), "nature": "observation", "date": {"$gte": depuis}}, {"_id": 0}
        )
    )
    return preparer_meteo(pd.DataFrame(docs)) if docs else None


def meteo_par_jour(meteo):
    """Résumé quotidien : pluie du jour, pluie sur 3 jours, jours sans pluie, vent max."""
    q = meteo.resample("1D").agg({"pluieMm": lambda s: s.sum(min_count=1), "ventKmh": "max"})
    m = pd.DataFrame(index=q.index)
    m["pluie_jour"] = q["pluieMm"]
    m["vent_max_jour"] = q["ventKmh"]
    m["pluie_3j"] = q["pluieMm"].rolling(3).sum()
    pluvieux = q["pluieMm"] >= 1.0
    m["jours_sans_pluie"] = (~pluvieux).groupby(pluvieux.cumsum()).cumsum().clip(upper=30)
    m.loc[q["pluieMm"].isna(), "jours_sans_pluie"] = np.nan
    return m


def variables_meteo_reel(meteo, seuil_pluie_mm=1.0):
    """Variables pluie / vent du modèle entraîné sur données réelles (notebook, section 3).

    Mêmes définitions que le notebook :
      pluie_jour, sans_pluie_j (jours depuis la dernière pluie >= 1 mm, plafonné à 60),
      pluie_7j, pluie_30j, vent_max, vent_moy.
    Le notebook utilise des m/s (Météo-France) alors que le schéma Meteo est en km/h : conversion ici.
    Hypothèse : pluieMm est une quantité par enregistrement (elle est sommée par jour).
    """
    q = meteo.resample("1D").agg({"pluieMm": lambda s: s.sum(min_count=1), "ventKmh": ["max", "mean"]})
    q.columns = ["pluie", "vent_max_kmh", "vent_moy_kmh"]
    pj = q["pluie"]
    pluvieux = pj.fillna(0) >= seuil_pluie_mm
    m = pd.DataFrame(index=q.index)
    m["pluie_jour"] = pj
    m["sans_pluie_j"] = pluvieux.groupby(pluvieux.cumsum()).cumcount().clip(upper=60)
    m["pluie_7j"] = pj.rolling(7, min_periods=5).sum()
    m["pluie_30j"] = pj.rolling(30, min_periods=20).sum()
    m["vent_max"] = q["vent_max_kmh"] / 3.6
    m["vent_moy"] = q["vent_moy_kmh"] / 3.6
    return m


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


def construire_jours(df, avec_cible=True, meteo=None):
    """Une ligne par jour : résumé des mesures + variables de tendance (+ météo si fournie)."""
    hor = df[COLONNES].resample("1h").mean().interpolate(limit=6)
    quot = hor.resample("1D").agg({
        "temperature": ["max", "min", "mean"],
        "humidite": ["min", "mean"],
        "pression": ["mean", "min"],
        "co2": ["mean", "max"],
    })
    quot.columns = ["_".join(c) for c in quot.columns]

    h13 = hor[hor.index.hour == 13][["temperature", "humidite", "pression"]].copy()
    h13.index = h13.index.normalize()
    j = quot.join(h13.add_suffix("_13h"))

    j["indice"] = indice_angstrom(j["humidite_13h"], j["temperature_13h"])
    j["niveau"] = niveau_depuis_indice(j["indice"].values)
    j["niveau_veille"] = j["niveau"].shift(1)
    j["d_pression_24h"] = j["pression_mean"].diff()
    j["d_tmax"] = j["temperature_max"].diff()
    j["tmax_3j"] = j["temperature_max"].rolling(3).mean()
    j["hmin_3j"] = j["humidite_min"].rolling(3).min()
    j["jour_sin"] = np.sin(2 * np.pi * j.index.dayofyear / 365.25)
    j["jour_cos"] = np.cos(2 * np.pi * j.index.dayofyear / 365.25)

    cols = list(FEATURES_RISQUE)
    if meteo is not None:
        j = j.join(meteo_par_jour(meteo))
        cols += FEATURES_METEO

    if avec_cible:
        j["cible"] = j["niveau"].shift(-1)  # niveau de risque du lendemain
        return j.dropna(subset=cols + ["cible"])
    return j.dropna(subset=cols)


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
