"""Injecte un faux départ de feu à la fin d'un CSV et vérifie que predire.py déclenche l'alerte.
Usage : python tester_feu.py [donnees.csv]
"""
import json, os, subprocess, sys, tempfile
import pandas as pd

DOSSIER = tempfile.gettempdir()  # fonctionne sous Windows, Linux et macOS

src = sys.argv[1] if len(sys.argv) > 1 else "donnees_simulees.csv"
df = pd.read_csv(src, parse_dates=["timestamp"]).drop(columns=["feu"], errors="ignore")
df = df[df["timestamp"] >= df["timestamp"].max() - pd.Timedelta(days=6)].reset_index(drop=True)

def lancer(d, nom):
    chemin = os.path.join(DOSSIER, nom)
    d.to_csv(chemin, index=False)
    r = subprocess.run([sys.executable, "predire.py", "--csv", chemin], capture_output=True, text=True)
    return json.loads(r.stdout)

normal = lancer(df, "test_normal.csv")
print("Sans feu  -> alerteDepartFeu =", normal["alerteDepartFeu"])

n = 6  # 6 dernières mesures : montée progressive du CO2 et de la température, baisse de l'humidité
for i in range(n):
    p = (i + 1) / n
    j = len(df) - n + i
    df.loc[j, "co2"] += 900 * p
    df.loc[j, "temperature"] += 5 * p
    df.loc[j, "humidite"] -= 15 * p
feu = lancer(df, "test_feu.csv")
print("Avec feu  -> alerteDepartFeu =", feu["alerteDepartFeu"])