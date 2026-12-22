"""Indice Forêt Météo (IFM / Fire Weather Index canadien, Van Wagner 1987).

Calcul jour par jour à partir de la température, de l'humidité relative, du vent et de la pluie.
Python : `python ifm.py` exécute le cas test de référence de Van Wagner & Pickett (1985).
"""
import numpy as np
import pandas as pd

# facteurs de longueur du jour (DMC) et d'évapotranspiration (DC), par mois (janvier à décembre)
LE1 = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.2, 8.0, 7.0, 6.0]
LF = [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6]


def jour_ifm(T, H, W, ro, mois, ffmc0, dmc0, dc0):
    """Un jour : T en °C, H en %, W vent en km/h, ro pluie en mm. Retourne (FFMC, DMC, DC, ISI, BUI, FWI)."""
    H = min(H, 100.0)

    # --- FFMC : humidité du litière fine
    mo = 147.2 * (101 - ffmc0) / (59.5 + ffmc0)
    if ro > 0.5:
        rf = ro - 0.5
        mr = mo + 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / rf))
        if mo > 150:
            mr += 0.0015 * (mo - 150) ** 2 * np.sqrt(rf)
        mo = min(mr, 250.0)
    ed = 0.942 * H ** 0.679 + 11 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
    if mo > ed:
        ko = 0.424 * (1 - (H / 100) ** 1.7) + 0.0694 * np.sqrt(W) * (1 - (H / 100) ** 8)
        m = ed + (mo - ed) * 10 ** (-(ko * 0.581 * np.exp(0.0365 * T)))
    else:
        ew = 0.618 * H ** 0.753 + 10 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
        if mo < ew:
            k1 = 0.424 * (1 - ((100 - H) / 100) ** 1.7) + 0.0694 * np.sqrt(W) * (1 - ((100 - H) / 100) ** 8)
            m = ew - (ew - mo) * 10 ** (-(k1 * 0.581 * np.exp(0.0365 * T)))
        else:
            m = mo
    ffmc = 59.5 * (250 - m) / (147.2 + m)

    # --- DMC : humidité de l'humus
    rk = 1.894 * (max(T, -1.1) + 1.1) * (100 - H) * LE1[mois - 1] * 1e-4
    if ro > 1.5:
        rw = 0.92 * ro - 1.27
        wmi = 20 + 280 / np.exp(0.023 * dmc0)
        if dmc0 <= 33:
            b = 100 / (0.5 + 0.3 * dmc0)
        elif dmc0 <= 65:
            b = 14 - 1.3 * np.log(dmc0)
        else:
            b = 6.2 * np.log(dmc0) - 17.2
        wmr = wmi + 1000 * rw / (48.77 + b * rw)
        pr = max(244.72 - 43.43 * np.log(wmr - 20), 0.0)
    else:
        pr = dmc0
    dmc = pr + rk

    # --- DC : sécheresse des couches profondes
    pe = max((0.36 * (max(T, -2.8) + 2.8) + LF[mois - 1]) / 2, 0.0)
    if ro > 2.8:
        rw = 0.83 * ro - 1.27
        smi = 800 * np.exp(-dc0 / 400)
        dr = max(dc0 - 400 * np.log(1 + 3.937 * rw / smi), 0.0)
    else:
        dr = dc0
    dc = dr + pe

    # --- ISI, BUI, FWI
    fw = np.exp(0.05039 * W)
    mc = 147.2 * (101 - ffmc) / (59.5 + ffmc)
    ff = 91.9 * np.exp(-0.1386 * mc) * (1 + mc ** 5.31 / 4.93e7)
    isi = 0.208 * fw * ff
    if dmc <= 0.4 * dc:
        bui = 0.8 * dmc * dc / (dmc + 0.4 * dc) if dmc + 0.4 * dc > 0 else 0.0
    else:
        bui = dmc - (1 - 0.8 * dc / (dmc + 0.4 * dc)) * (0.92 + (0.0114 * dmc) ** 1.7)
    bui = max(bui, 0.0)
    fd = 0.626 * bui ** 0.809 + 2 if bui <= 80 else 1000 / (25 + 108.64 * np.exp(-0.023 * bui))
    b = 0.1 * isi * fd
    fwi = np.exp(2.72 * (0.434 * np.log(b)) ** 0.647) if b > 1 else b
    return ffmc, dmc, dc, isi, bui, fwi


COLONNES_IFM = ["ffmc", "dmc", "dc", "isi", "bui", "fwi"]


def avancer_ifm(etat, index, T, H, W, pluie):
    """Fait avancer l'IFM jour par jour à partir de l'état de la veille.

    etat : (FFMC, DMC, DC) de la veille ; index : dates (une par jour, consécutives) ;
    T (°C), H (%), W (vent en km/h), pluie (mm sur la journée) : tableaux de même longueur.
    """
    T, H, W, pluie = (np.asarray(x, dtype=float) for x in (T, H, W, pluie))
    mois = pd.DatetimeIndex(index).month.values
    sortie = np.empty((len(T), 6))
    f, p, d = etat
    for i in range(len(T)):
        f, p, d, isi, bui, fwi = jour_ifm(T[i], H[i], W[i], pluie[i], mois[i], f, p, d)
        sortie[i] = (f, p, d, isi, bui, fwi)
    return pd.DataFrame(sortie, index=index, columns=COLONNES_IFM)


def calculer_ifm(index, T, H, W, pluie, depart=(85.0, 6.0, 15.0), echauffement=365):
    """Série quotidienne continue. `index` : dates ; T, H, W, pluie : tableaux de même longueur.

    L'IFM a une longue mémoire (surtout le DC) : on calcule d'abord un an pour obtenir l'état d'un
    même jour de l'année suivante, puis on relance depuis le début avec cet état comme départ.
    """
    premiere = avancer_ifm(depart, index, T, H, W, pluie)
    etat = tuple(premiere.iloc[min(echauffement, len(premiere) - 1)][["ffmc", "dmc", "dc"]])
    return avancer_ifm(etat, index, T, H, W, pluie)


if __name__ == "__main__":
    # cas test de référence (Van Wagner & Pickett 1985) : avril, 17 °C, 42 %, 25 km/h, 0 mm,
    # codes de départ FFMC 85, DMC 6, DC 15
    r = jour_ifm(17, 42, 25, 0, 4, 85, 6, 15)
    attendu = (87.692, 8.545, 19.013, 10.853, 8.490, 10.096)
    for nom, v, a in zip(("FFMC", "DMC", "DC", "ISI", "BUI", "FWI"), r, attendu):
        print(f"{nom:5} calculé {v:8.3f}   référence {a:8.3f}   {'OK' if abs(v - a) < 0.01 else 'ÉCART'}")
