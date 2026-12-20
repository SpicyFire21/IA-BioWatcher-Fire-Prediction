"""Génère un jeu de données SIMULÉ : température, pression, humidité, CO2, + événements de feu.

Usage : python generer_donnees.py [nb_jours] [fichier_sortie]
À remplacer par vos vraies mesures dès que vous en avez (mêmes colonnes + 'timestamp').
La colonne 'feu' (1 = départ de feu simulé) ne sert qu'à évaluer le détecteur.
"""
import os
import sys

import numpy as np
import pandas as pd

N_JOURS = int(sys.argv[1]) if len(sys.argv) > 1 else 1095
SORTIE = sys.argv[2] if len(sys.argv) > 2 else "donnees_simulees.csv"
PAS_MIN = 10
rng = np.random.default_rng(42)


def ar1(n, tau, ecart_type):
    """Bruit corrélé dans le temps (tau = durée de mémoire en pas)."""
    phi = 1 - 1 / tau
    sigma = ecart_type * np.sqrt(1 - phi ** 2)
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


n = N_JOURS * 24 * 60 // PAS_MIN
t = pd.date_range("2023-01-01", periods=n, freq=f"{PAS_MIN}min")
heure = t.hour.values + t.minute.values / 60
jour = t.dayofyear.values
cycle = (1 - np.cos(2 * np.pi * (jour - 15) / 365)) / 2  # 0 en janvier, 1 en juillet

# Pression : variations lentes de type "perturbations météo"
pression = 1015 + ar1(n, 1000, 8) + rng.normal(0, 0.15, n)

# Température : saison + cycle jour/nuit (plus marqué l'été) + météo + effet de la pression
saison = 14 - 9 * np.cos(2 * np.pi * (jour - 15) / 365)
amplitude = 3 + 3 * cycle
temperature = (saison + amplitude * np.sin(2 * np.pi * (heure - 9) / 24)
               + ar1(n, 430, 3.5) + 0.25 * (pression - 1015) + rng.normal(0, 0.2, n))

# Humidité : anti-corrélée à la température et à la pression
humidite = (70 - 2.2 * (temperature - 15) + ar1(n, 300, 7)
            - 0.8 * (pression - 1015) + rng.normal(0, 1.2, n))
humidite = np.clip(humidite, 15, 100)

# CO2 (ppm) : fond ~420, un peu plus haut la nuit
co2 = 420 + 20 * np.cos(2 * np.pi * (heure - 4) / 24) + ar1(n, 60, 8) + rng.normal(0, 4, n)

# Événements de feu simulés (mai-octobre) : CO2 en hausse, température en hausse, humidité en baisse
feu = np.zeros(n, dtype=int)
mois = t.month.values
candidats = np.flatnonzero((mois >= 5) & (mois <= 10))
nb_feux = max(10, N_JOURS // 18)
for d in rng.choice(candidats, size=nb_feux, replace=False):
    duree = int(rng.integers(6, 19))  # 1 à 3 h
    if d + duree + 12 >= n:
        continue
    profil = np.sin(np.pi * np.arange(duree) / duree) ** 0.7
    co2[d:d + duree] += rng.uniform(400, 1500) * profil
    temperature[d:d + duree] += rng.uniform(2, 7) * profil
    humidite[d:d + duree] -= rng.uniform(5, 20) * profil
    feu[d:d + duree] = 1

# Fausses pistes : pics de CO2 seuls (véhicule, passage de personnes), sans feu
for d in rng.choice(n - 5, size=N_JOURS // 7, replace=False):
    co2[d:d + int(rng.integers(1, 4))] += rng.uniform(150, 500)

humidite = np.clip(humidite, 5, 100)

df = pd.DataFrame({
    "timestamp": t,
    "temperature": temperature.round(2),
    "pression": pression.round(2),
    "humidite": humidite.round(1),
    "co2": co2.round(0),
    "feu": feu,
})
df.to_csv(SORTIE, index=False)
nb_evenements = int(((np.diff(feu, prepend=0)) == 1).sum())
print(f"{len(df)} lignes, {N_JOURS} jours, {nb_evenements} événements de feu simulés -> {SORTIE}")

# Météo simulée : une observation par jour, même format que le schéma Mongoose "Meteo"
# (placée à la fin pour ne pas changer les mesures de capteurs ci-dessus)
quot = pd.DataFrame({"p": pression, "h": humidite}, index=t).resample("1D").mean()
nb = len(quot)
score = (1012 - quot["p"]) / 4 + (quot["h"] - 75) / 12 + rng.normal(0, 0.8, nb)
proba_pluie = 1 / (1 + np.exp(-(score - 1)))
pluie = np.where(rng.random(nb) < proba_pluie, rng.gamma(1.5, 3.0, nb), 0.0).round(1)
vent = np.clip(10 + 0.9 * (1015 - quot["p"]) + ar1(nb, 3, 6) + rng.normal(0, 3, nb), 2, 90).round(0)
meteo = pd.DataFrame({
    "date": quot.index.strftime("%Y-%m-%d"),
    "nature": "observation",
    "pluieMm": pluie,
    "ventKmh": vent,
    "directionVent": rng.choice(["N", "NE", "E", "SE", "S", "SO", "O", "NO"], nb),
})
fichier_meteo = os.path.join(os.path.dirname(SORTIE), "meteo_simulee.csv")
meteo.to_csv(fichier_meteo, index=False)
print(f"{nb} jours de météo simulée -> {fichier_meteo}")
