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


def construire_jours(df, avec_cible=True):
    """Une ligne par jour : résumé des mesures + variables de tendance."""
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

    if avec_cible:
        j["cible"] = j["niveau"].shift(-1)  # niveau de risque du lendemain
        return j.dropna(subset=FEATURES_RISQUE + ["cible"])
    return j.dropna(subset=FEATURES_RISQUE)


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
