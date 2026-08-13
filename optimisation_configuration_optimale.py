#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
OPTIMISATION GLOBALE — CONFIGURATION OPTIMALE FENÊTRE INTELLIGENTE
================================================================================
MITACS Globalink 2026 — Projet 50327 | Pr. Eric Bibeau, Université du Manitoba
Stagiaire : Sirine Brahem (ENIM)

CE SCRIPT NE RÉ-IMPLÉMENTE AUCUNE PHYSIQUE : il importe et orchestre
untitled9_CORRIGE_reflecteur.py (le moteur validé — vitrage réel, réflecteur
additif+calendrier saisonnier, PCM Phase 1/2 corrigés, cadre ISO) pour
générer PLUSIEURS configurations candidates, les évaluer avec un score
composite unique, et en extraire LA configuration optimale.

MÉTHODOLOGIE
------------
Étape 1 — Fenêtre + PCM : réutilise generate_phase2_configs() (468
          configurations déjà validées : n_ae×t_ae×pcm_pos×n_air×t_pcm,
          filtrées par compatibilité T_fusion, marge de condensation,
          épaisseur totale). Garde les N meilleures par leur score interne
          (R×VLT×marge).
Étape 2 — Vitrage : pour chaque candidat retenu, teste un sous-ensemble de
          vitrages réels (GLAZING_DB) via solve()/transparency().
Étape 3 — Réflecteur : pour chaque candidat retenu, cherche le meilleur
          réflecteur (type × tilt × azimut × nombre) via REFLECTEUR_DB et
          le modèle additif corrigé + calendrier saisonnier confirmé.
Étape 4 — Cadre : U fenêtre complète (ISO, formule 0.85/0.15) pour le
          meilleur cadre réel (fram.txt).
Étape 5 — Score composite J combinant R (proximité à la cible 40), VLT,
          énergie totale captée (zone réflecteur + PCM), coût, marge de
          condensation — classement de TOUTES les configurations
          combinées, extraction de LA configuration optimale finale.

UTILISATION
-----------
    python3 optimisation_configuration_optimale.py
================================================================================
"""

import os
import time

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from common import (
    AREA, FRAME_DB, GLAZING_DB, L_CADRE, PAL, R_SI_TO_IMP, R_TARGET, SIDE_M,
    get_glazing, load_climat, setup, sun_angles_vertical_sud
)

from thermal_analysis import (
    U_fenetre_complete, WinCfg, solve, transparency
)

from pcm_analysis import (
    PCM_CANDID, generate_phase2_configs, simulate_annual_phase2
)

from solar_reflector import (
    REFLECTEUR_DB, facteur_redirection_fenetre,
    gain_solaire_avec_reflecteur, orientation_heliostat
)


# ══════════════════════════════════════════════════════════════════════════
# 0. IMPORT DU MOTEUR PHYSIQUE VALIDÉ
# ══════════════════════════════════════════════════════════════════════════
# CORRIGÉ (relié aux 5 modules décomposés, demande utilisatrice) : ce
# script importait auparavant untitled9_modifie_1m20_prix200.py (l'ancien
# fichier monolithique) via importlib — remplacé par les imports directs
# depuis les 5 modules scientifiques décomposés (common, thermal_analysis,
# frame_glazing, pcm_analysis, solar_reflector), la même architecture que
# main.py. Toutes les références "xxx" ont été remplacées par "xxx"
# (import direct dans l'espace de noms), et bénéficient automatiquement de
# TOUTES les corrections faites depuis (vitrage Low-E V19578 par défaut,
# base réflecteurs Miroir_vs_Smart, T_IN_DESIGN=25°C, bug SHGC codé en dur
# corrigé, PCM SP-21).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()


OUT_DIR = os.path.join(_THIS_DIR, "resultats_optimisation_globale")
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════
# FIDÉLITÉ AU NOTEBOOK — écrasement de common.OUT_DIR
# ══════════════════════════════════════════════════════════════════════════
# Dans le notebook (espace de noms unique), cette redéfinition de OUT_DIR
# écrasait celle de `common`, si bien que TOUTES les figures passant par
# common.savefig() — figP1, figP2, figP3, figP4, figP5, figP6 — étaient en
# fait écrites dans resultats_optimisation_globale/ et non dans
# resultats_PFE_V3/. Les figures passant par common._savefig_v3() (la grande
# majorité) n'étaient pas concernées.
#
# La ligne ci-dessous reproduit EXACTEMENT ce comportement, pour que les
# fichiers de sortie soient identiques à ceux du notebook.
# → Commentez-la si vous préférez que les figures PCM aillent dans
#   resultats_PFE_V3/ (c'est probablement l'emplacement voulu à l'origine,
#   mais c'est un changement d'emplacement de fichiers, donc je ne le fais
#   pas sans votre accord).
import common as _common
_common.OUT_DIR = OUT_DIR


# ══════════════════════════════════════════════════════════════════════════
# 1. PONDÉRATIONS DU SCORE COMPOSITE (exposées pour justification/mémoire)
# ══════════════════════════════════════════════════════════════════════════
POIDS = {"R": 0.30, "energie": 0.30, "VLT": 0.15, "cout": 0.10, "cyclage_pcm": 0.15}
BORNES = {"R_imp": (20.0, 100.0), "energie_kWh": (0.0, 900.0),
          "VLT_pct": (0.0, 40.0), "cout_CAD": (100.0, 3000.0),
          "cyclage_pcm_h": (0.0, 2000.0)}


def _norm(val, cle, hi_is_good=True):
    lo, hi = BORNES[cle]
    n = min(max((val - lo) / (hi - lo), 0.0), 1.0)
    return n if hi_is_good else 1 - n


def score_composite(R_imp, energie_kWh, VLT_pct, cout_CAD, cyclage_pcm_h, marge_cond_C):
    """Score J ∈[0,1], -inf si contrainte dure violée (R hors bande, condensation)."""
    if abs(R_imp - R_TARGET) > 8.0:      # bande élargie (±8, cohérent avec le run complet)
        return -np.inf
    if marge_cond_C < 1.0:
        return -np.inf
    r_prox = 1.0 - min(abs(R_imp - R_TARGET) / 8.0, 1.0)
    return (POIDS["R"] * r_prox
            + POIDS["energie"] * _norm(energie_kWh, "energie_kWh")
            + POIDS["VLT"] * _norm(VLT_pct, "VLT_pct")
            + POIDS["cout"] * _norm(cout_CAD, "cout_CAD", hi_is_good=False)
            + POIDS["cyclage_pcm"] * _norm(cyclage_pcm_h, "cyclage_pcm_h"))


def cout_configuration(n_ae, t_ae_mm, glaz_ext, glaz_int, pcm_pos, t_pcm_mm, pcm_id,
                        refl_id, n_reflecteurs, cadre_id):
    """Coût matière approximatif [CAD] pour la fenêtre 1.20×1.20m."""
    ge = get_glazing(glaz_ext); gi = get_glazing(glaz_int)
    c = (ge.get("prix", 40) + gi.get("prix", 40)) * AREA
    c += 3.5 * n_ae * t_ae_mm * AREA        # aérogel ~3.5 CAD/m²/mm
    if pcm_pos != "none" and pcm_id and pcm_id in PCM_CANDID:
        p = PCM_CANDID[pcm_id]
        rho_m = (p["rho_s"] + p["rho_l"]) / 2
        masse = rho_m * (t_pcm_mm/1000.0) * AREA
        c += p["prix"] * masse
    if refl_id in REFLECTEUR_DB:
        c += REFLECTEUR_DB[refl_id]["prix_CAD_m2"] * AREA * n_reflecteurs
    U_cadre = FRAME_DB[cadre_id]["U_Wm2K"]
    prix_ml = 25.0 if U_cadre < 2.0 else (35.0 if U_cadre < 3.0 else 45.0)
    c += prix_ml * L_CADRE
    return c


# ══════════════════════════════════════════════════════════════════════════
# 2. ÉNERGIE ANNUELLE DU RÉFLECTEUR (rapide — réutilise gain_solaire_avec_reflecteur)
# ══════════════════════════════════════════════════════════════════════════
def energie_annuelle_reflecteur(df_climat, SHGC_0, refl_dicts, pcm_id=None, facteur_echelle=1.0,
                                  mode="fixe", alt_target_deg=50.9, azim_target_deg=0.0):
    """Somme sur le climat [kWh] : énergie CAPTÉE (brute, à la fenêtre) +
    énergie zone + PCM via le(s) réflecteur(s), modèle additif corrigé +
    calendrier saisonnier (déjà dans solar_reflector.py).
    CORRIGÉ (audit) : Q_reflechi_brut_W (res[4], l'énergie captée par les
    miroirs À LA FENÊTRE, avant filtrage SHGC) était calculée par
    gain_solaire_avec_reflecteur() mais jamais récupérée ni retournée ici
    — seuls Q_zone (res[5]) et Q_pcm (res[6]) étaient suivis. Ajoutée
    comme 3e valeur de retour.
    CORRIGÉ : facteur_echelle permet de remettre à l'échelle annuelle un
    calcul fait sur un sous-échantillon du climat (ex. 1/6 des heures en
    mode rapide) — avant, un calcul sur climat sous-échantillonné était
    étiqueté "kWh/an" sans être multiplié par le facteur d'échelle,
    sous-estimant la vraie valeur annuelle d'un facteur = 1/échantillonnage.

    CORRIGÉ (relié aux modules décomposés) : applique maintenant le
    FACTEUR DE REDIRECTION GÉOMÉTRIQUE (facteur_redirection_fenetre —
    intersection rayon réfléchi/fenêtre, cf. solar_reflector.py) à
    Q_zone et Q_pcm — SANS cette correction, cette fonction traitait
    (comme l'ancien code) toute l'énergie réfléchie comme utile, même
    quand le miroir ne vise pas du tout la fenêtre (cf. bug trouvé et
    corrigé le mois dernier : un miroir mal orienté peut avoir un
    facteur de redirection proche de 0 malgré une captation brute
    élevée). mode="fixe" (orientation constante) ou "tracking"
    (héliostat, orientation recalculée chaque heure).
    """
    dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
    Q_zone_tot = Q_pcm_tot = Q_brut_tot = 0.0
    for _, row in df_climat.iterrows():
        mo, da, hr = int(row["Month"]), int(row["Day"]), int(row["Hour"])
        GHI = float(row.get("GHI", 0)); DNI = float(row.get("DNI", 0)); DHI = float(row.get("DHI", 0))
        sun = sun_angles_vertical_sud(mo, da, hr)
        az_s0 = sun["azim_deg"] - 180.0
        for refl in refl_dicts:
            if mode == "tracking":
                tilt_r, azim_r = orientation_heliostat(sun["alt_deg"], sun["azim_deg"],
                                                         azim_target_deg, alt_target_deg)
            else:
                tilt_r, azim_r = refl["tilt_deg"], refl["azim_offset_deg"]
            res = gain_solaire_avec_reflecteur(
                GHI, DNI, DHI, SHGC_0, mo, da, hr,
                refl["rho"], refl["C_geom"], refl["eta_opt"],
                tilt_r, azim_r, pcm_id=pcm_id)
            f_redir = facteur_redirection_fenetre(tilt_r, azim_r, sun["alt_deg"], az_s0,
                                                    azim_target_deg=azim_target_deg,
                                                    alt_target_deg=alt_target_deg)
            Q_brut_tot += res[4]                # Q_reflechi_brut_W (captation, non filtrée par redirection)
            Q_zone_tot += res[5] * f_redir       # Q_reflechi_zone_W — CORRIGÉ (redirection appliquée)
            Q_pcm_tot  += res[6] * f_redir       # Q_reflechi_pcm_W — CORRIGÉ (redirection appliquée)
    return ((Q_zone_tot / 1000.0) * facteur_echelle,
            (Q_pcm_tot / 1000.0) * facteur_echelle,
            (Q_brut_tot / 1000.0) * facteur_echelle)   # kWh/an — (zone, pcm, brut/capté)


def meilleur_reflecteur(df_climat, SHGC_0, pcm_id=None, top_types=6,
                          tilts=(15, 30, 45, 60, 75), azims=(-30, -15, 0, 15, 30),
                          facteur_echelle=1.0, mode="fixe",
                          alt_target_deg=50.9, azim_target_deg=0.0):
    """Cherche le meilleur (type, tilt, azimut, N) — grille réduite pour
    rester rapide dans la boucle d'optimisation ; réutilise REFLECTEUR_DB
    et le modèle additif corrigé. facteur_echelle : cf. energie_annuelle_reflecteur.

    AJOUTÉ (demande utilisatrice) : mode="fixe" (défaut, comportement
    d'origine — recherche tilt×azim) ou mode="tracking" (suivi solaire,
    héliostat). En tracking, AUCUNE recherche tilt/azim n'est nécessaire
    (l'orientation est recalculée dynamiquement chaque heure par
    orientation_heliostat() — le facteur de redirection est garanti égal à
    1.0 à chaque heure active, par construction). L'étape D2 (grille
    tilt×azim) est donc sautée en mode tracking, rendant cette fonction
    PLUS RAPIDE en tracking qu'en fixe."""
    # D1 — présélection des types (position par défaut 45°/0°, ignorée en tracking)
    scores_types = []
    for rid, r in REFLECTEUR_DB.items():
        Qz, Qp, Qb = energie_annuelle_reflecteur(
            df_climat, SHGC_0, [{**r, "tilt_deg": 45.0, "azim_offset_deg": 0.0}], pcm_id,
            facteur_echelle, mode=mode, alt_target_deg=alt_target_deg, azim_target_deg=azim_target_deg)
        scores_types.append((rid, Qz + Qp))
    scores_types.sort(key=lambda x: x[1], reverse=True)
    candidats = [rid for rid, _ in scores_types[:top_types]]
    best_rid = candidats[0]
    r0 = REFLECTEUR_DB[best_rid]

    if mode == "tracking":
        # Pas de recherche tilt/azim — orientation dynamique par construction
        Qz, Qp, Qb = energie_annuelle_reflecteur(
            df_climat, SHGC_0, [{**r0, "tilt_deg": 0.0, "azim_offset_deg": 0.0}], pcm_id,
            facteur_echelle, mode="tracking", alt_target_deg=alt_target_deg, azim_target_deg=azim_target_deg)
        best = {"refl_id": best_rid, "tilt_deg": 0.0, "azim_deg": 0.0,
                "Q_zone_kWh": Qz, "Q_pcm_kWh": Qp, "Q_capte_kWh": Qb, "Q_tot": Qz + Qp}
    else:
        # D2 — grille tilt×azimut sur le meilleur type (mode fixe uniquement)
        best = {"refl_id": best_rid, "tilt_deg": 45.0, "azim_deg": 0.0, "Q_tot": -1}
        for t in tilts:
            for a in azims:
                Qz, Qp, Qb = energie_annuelle_reflecteur(
                    df_climat, SHGC_0, [{**r0, "tilt_deg": t, "azim_offset_deg": a}], pcm_id, facteur_echelle,
                    mode="fixe", alt_target_deg=alt_target_deg, azim_target_deg=azim_target_deg)
                if Qz + Qp > best["Q_tot"]:
                    best = {"refl_id": best_rid, "tilt_deg": t, "azim_deg": a,
                            "Q_zone_kWh": Qz, "Q_pcm_kWh": Qp, "Q_capte_kWh": Qb, "Q_tot": Qz + Qp}

    # D3 — nombre de réflecteurs (1-3). En tracking, tous identiques (même
    # orientation dynamique) — pas d'écart d'azimut nécessaire (cf.
    # etude_multi_tracking : N miroirs identiques = N x énergie d'un seul).
    if mode == "tracking":
        best_n, best_Q = 1, best["Q_tot"]
        for n in (2, 3):
            refls = [{**r0, "tilt_deg": 0.0, "azim_offset_deg": 0.0} for _ in range(n)]
            Qz, Qp, Qb = energie_annuelle_reflecteur(df_climat, SHGC_0, refls, pcm_id, facteur_echelle,
                                                        mode="tracking", alt_target_deg=alt_target_deg,
                                                        azim_target_deg=azim_target_deg)
            if Qz + Qp > best_Q:
                best_Q, best_n = Qz + Qp, n
                best.update({"Q_zone_kWh": Qz, "Q_pcm_kWh": Qp, "Q_capte_kWh": Qb, "Q_tot": Qz + Qp})
    else:
        azims_n = {1: [best["azim_deg"]], 2: [best["azim_deg"]-20, best["azim_deg"]+20],
                   3: [best["azim_deg"]-20, best["azim_deg"], best["azim_deg"]+20]}
        best_n, best_Q = 1, best["Q_tot"]
        for n, azs in azims_n.items():
            refls = [{**r0, "tilt_deg": best["tilt_deg"], "azim_offset_deg": a} for a in azs]
            Qz, Qp, Qb = energie_annuelle_reflecteur(df_climat, SHGC_0, refls, pcm_id, facteur_echelle,
                                                        mode="fixe", alt_target_deg=alt_target_deg,
                                                        azim_target_deg=azim_target_deg)
            if Qz + Qp > best_Q:
                best_Q, best_n = Qz + Qp, n
                best.update({"Q_zone_kWh": Qz, "Q_pcm_kWh": Qp, "Q_capte_kWh": Qb, "Q_tot": Qz + Qp})
    best["n_reflecteurs"] = best_n
    best["mode"] = mode
    return best


# ══════════════════════════════════════════════════════════════════════════
# 3. ORCHESTRATION — génère plusieurs configurations, en extrait l'optimale
# ══════════════════════════════════════════════════════════════════════════
def optimiser(rapide=True, n_candidats_fenetre=12, n_glazing_test=6, mode_reflecteur="tracking"):
    t0 = time.time()
    print("="*72)
    print("  OPTIMISATION GLOBALE — CONFIGURATION OPTIMALE")
    print(f"  Cible R={R_TARGET:.0f} (bande ±8) | Fenêtre {SIDE_M}×{SIDE_M}m | Winnipeg")
    print(f"  Réflecteur : mode {mode_reflecteur.upper()}"
          + (" (héliostat, orientation dynamique)" if mode_reflecteur == "tracking" else " (position fixe optimisée)"))
    print("="*72)

    df_climat, year = load_climat()
    df_recherche = df_climat.iloc[::6].reset_index(drop=True) if rapide else df_climat
    print(f"  Climat : {len(df_recherche)} h ({'sous-échantillon 1/6 — mode rapide' if rapide else 'complet'})")

    # ── Étape 1 : meilleures configs fenêtre+PCM (Phase 2, déjà validées) ──
    print("\n[1/4] Sélection des meilleures configurations fenêtre+PCM (Phase 2)...")
    configs_p2 = generate_phase2_configs()
    valides = [c for c in configs_p2 if c["valid"]]
    print(f"  {len(configs_p2)} générées, {len(valides)} valides")

    # CORRIGÉ : position PCM extérieure ('ext') EXCLUE sur demande explicite
    # — ainsi que les doubles couches (ext+int, mid+int). Ne restent que les
    # positions PCM intérieures ('mid' ou 'int'), plus 'none' comme référence
    # sans PCM. Une position extérieure expose le PCM directement au froid
    # extrême (-33°C design), loin de sa zone de confort thermique utile.
    positions_simples = {"none", "mid", "int"}
    valides = [c for c in valides if c["pcm_pos"] in positions_simples]
    print(f"  {len(valides)} valides après restriction aux positions PCM intérieures "
          f"(mid OU int — 'ext' et les doubles couches exclus)")

    # AJOUTÉ (demande utilisatrice) : élimine les configurations avec
    # cavité(s) d'air (n_air > 0) — ne garde que les assemblages sans
    # interstice d'air entre les couches d'aérogel/PCM.
    n_avant_air = len(valides)
    valides = [c for c in valides if c.get("n_air", 0) == 0]
    print(f"  {len(valides)} valides après élimination des cavités d'air "
          f"(n_air=0 uniquement — {n_avant_air - len(valides)} configs avec gap d'air exclues)")

    # MODIFIÉ (demande utilisatrice — forcer le PCM dans les configs) :
    # les candidats SANS PCM ("none") sont maintenant EXCLUS entièrement
    # — toutes les configurations évaluées et retenues contiennent un PCM.
    avec_pcm = [c for c in valides if c["pcm_pos"] != "none"]
    for c in avec_pcm:
        c["_score_pcm"] = c["score"] * (1 + c["E_pcm_Wh"] / 1000.0)
    avec_pcm.sort(key=lambda c: c["_score_pcm"], reverse=True)

    top_fenetre = avec_pcm[:n_candidats_fenetre]
    print(f"  {len(top_fenetre)} retenues : toutes AVEC PCM (score×capacité) "
          f"— candidats sans PCM exclus sur demande")

    # ── Étape 2-3-4 : pour chaque candidat, teste vitrage + réflecteur + cadre ──
    print(f"\n[2/4] Évaluation complète (vitrage × réflecteur × cadre) "
          f"pour {len(top_fenetre)} candidats fenêtre+PCM...")
    # CORRIGÉ : le vitrage était choisi par VLT maximal SEUL, sans regarder
    # le SHGC — cela sélectionnait un verre quasi-clair (SHGC≈0.76, aucun
    # contrôle solaire) plutôt qu'un vrai Low-E, ce qui gonflait ensuite
    # artificiellement l'énergie transmise par le réflecteur (proportionnelle
    # au SHGC). On restreint maintenant aux vitrages Low-E réalistes
    # (émissivité < 0.3, cohérent avec un design R-40 climat froid) et on
    # classe par un score combiné SHGC+VLT, pas VLT seul.
    glazing_df = GLAZING_DB
    e_col = "e_i" if "e_i" in glazing_df.columns else None
    if e_col is not None:
        glazing_lowE_df = glazing_df[glazing_df[e_col] < 0.30]
    else:
        glazing_lowE_df = glazing_df
    # MODIFIÉ (demande utilisatrice — favoriser un SHGC plus élevé) : les
    # candidats Low-E sont maintenant triés par SHGC décroissant avant de
    # prendre les n_glazing_test premiers — auparavant l'ordre naturel de
    # la base de données était utilisé, ce qui pouvait exclure des
    # vitrages à SHGC élevé (ex. V19578, SHGC=0.89) du pool testé.
    glazing_lowE = glazing_lowE_df.sort_values("SHGC", ascending=False).index.tolist()
    glazing_ids = glazing_lowE[:n_glazing_test] if glazing_lowE else list(glazing_df.index)[:n_glazing_test]
    print(f"  Vitrages testés (Low-E, ε<0.30, triés SHGC décroissant) : {glazing_ids}")
    cadre_id = min(FRAME_DB, key=lambda k: FRAME_DB[k]["U_Wm2K"])

    # Facteur d'échelle pour remettre les calculs sur climat sous-échantillonné
    # à l'échelle annuelle réelle (CORRIGÉ — voir energie_annuelle_reflecteur)
    facteur_echelle = len(df_climat) / len(df_recherche)
    print(f"  Facteur d'échelle climat (rapide→annuel) : ×{facteur_echelle:.2f}")

    resultats = []
    for i, c in enumerate(top_fenetre):
        print(f"  [{i+1}/{len(top_fenetre)}] {c['id']} n_ae={c['n_ae']}×{c['t_ae_mm']}mm "
              f"pcm={c['pcm_pos']} t_pcm={c['t_pcm_mm']}mm ...", end=" ", flush=True)

        # Meilleur vitrage pour ce n_ae — score combiné SHGC (gain passif
        # hiver utile) + VLT, parmi les Low-E réalistes uniquement
        # MODIFIÉ (demande utilisatrice — favoriser un SHGC plus élevé) :
        # le plafond SHGC à 0.45 est retiré (empêchait un verre à SHGC=0.89
        # de se démarquer d'un verre à SHGC=0.41) et le poids du SHGC dans
        # le score est augmenté (0.7 au lieu de 0.5) pour privilégier
        # davantage le gain solaire passif dans le choix du vitrage.
        best_glaz, best_R_imp, best_VLT, best_SHGC_score = None, None, None, -1
        for ge in glazing_ids:
            for gi in glazing_ids:
                try:
                    cfg_w = WinCfg(glaz_ext=ge, glaz_int=gi, t_ae_mm=c["t_ae_mm"], n_ae=c["n_ae"])
                except ValueError:
                    continue
                r_h = solve(cfg_w)
                if abs(r_h["R_win_imp"] - R_TARGET) > 8.0:
                    continue
                tv = transparency(cfg_w)
                score_g = 0.7 * r_h["SHGC"] + 0.3 * tv["Tv_pct"]/100.0
                if score_g > best_SHGC_score:
                    best_glaz, best_R_imp, best_VLT = (ge, gi), r_h["R_win_imp"], tv["Tv_pct"]
                    best_SHGC_score = score_g
        if best_glaz is None:
            print("aucun vitrage Low-E dans la bande R — ignoré")
            continue
        cfg_w = WinCfg(glaz_ext=best_glaz[0], glaz_int=best_glaz[1],
                            t_ae_mm=c["t_ae_mm"], n_ae=c["n_ae"])
        r_h = solve(cfg_w)

        # Meilleur réflecteur pour ce SHGC (climat sous-échantillonné pour la
        # recherche, résultat remis à l'échelle annuelle réelle)
        best_refl = meilleur_reflecteur(df_recherche, r_h["SHGC"], pcm_id=c["pcm_id"],
                                          facteur_echelle=facteur_echelle, mode=mode_reflecteur)

        # Cadre (meilleur U réel) — R cadre SEUL ET R fenêtre complète
        # rapportés séparément pour éviter toute confusion entre les deux
        r_cadre = U_fenetre_complete(r_h, cadre_id=cadre_id)
        R_cadre_seul_imp = R_SI_TO_IMP / FRAME_DB[cadre_id]["U_Wm2K"]

        # Énergie PCM ANNUELLE réelle — CORRIGÉ : calculée sur le climat
        # COMPLET (pas le sous-échantillon) car le comptage de croisements
        # de phase dépend de la SÉQUENCE d'heures consécutives ; sous-
        # échantillonner fausserait le nombre de croisements détectés
        # (contrairement à une simple somme d'énergie, qu'on peut remettre
        # à l'échelle par un facteur — un COMPTAGE d'événements, non).
        E_pcm_annuelle_kWh, croisements_pcm = 0.0, 0
        if c["pcm_pos"] != "none":
            res_pcm_ann = simulate_annual_phase2(c, df_climat)
            if res_pcm_ann:
                E_pcm_annuelle_kWh = res_pcm_ann["E_pcm_ann_Wh"] / 1000.0
                croisements_pcm = res_pcm_ann["croisements_pcm"]

        # Coût + marge condensation + score composite
        cout = cout_configuration(c["n_ae"], c["t_ae_mm"], best_glaz[0], best_glaz[1],
                                    c["pcm_pos"], c["t_pcm_mm"], c["pcm_id"],
                                    best_refl["refl_id"], best_refl["n_reflecteurs"], cadre_id)
        energie_tot = best_refl["Q_zone_kWh"] + best_refl["Q_pcm_kWh"] + E_pcm_annuelle_kWh
        cyclage_pcm_h = 0.0

        J = score_composite(r_h["R_win_imp"], energie_tot, best_VLT, cout,
                             cyclage_pcm_h, c["margin_cond"])

        resultats.append({
            "config_id": c["id"], "n_ae": c["n_ae"], "t_ae_mm": c["t_ae_mm"],
            "pcm_pos": c["pcm_pos"], "pcm_id": c["pcm_id"], "t_pcm_mm": c["t_pcm_mm"],
            "n_air": c["n_air"], "glaz_ext": best_glaz[0], "glaz_int": best_glaz[1],
            "R_imp": r_h["R_win_imp"], "VLT_pct": best_VLT, "SHGC": r_h["SHGC"],
            "marge_cond_C": c["margin_cond"],
            "refl_id": best_refl["refl_id"], "refl_nom": REFLECTEUR_DB[best_refl["refl_id"]]["nom"],
            "refl_tilt_deg": best_refl["tilt_deg"], "refl_azim_deg": best_refl["azim_deg"],
            "refl_mode": best_refl.get("mode", "fixe"),
            "n_reflecteurs": best_refl["n_reflecteurs"],
            "Q_zone_kWh_an": best_refl["Q_zone_kWh"], "Q_pcm_reflecteur_kWh_an": best_refl["Q_pcm_kWh"],
            "Q_capte_fenetre_kWh_an": best_refl.get("Q_capte_kWh", 0.0),
            "E_pcm_capacite_kWh": c["E_pcm_Wh"]/1000.0,
            "E_pcm_annuelle_kWh": E_pcm_annuelle_kWh, "croisements_pcm_an": croisements_pcm,
            "energie_totale_kWh": energie_tot,
            "cadre_id": cadre_id, "cadre_nom": FRAME_DB[cadre_id]["nom"],
            "R_cadre_seul_imp": R_cadre_seul_imp,
            "R_complet_imp": r_cadre["R_complet_imp"],
            "cout_CAD": cout, "J": J,
        })
        print(f"J={J:.4f}" if J > -np.inf else "hors contraintes")

    df_res = pd.DataFrame(resultats).sort_values("J", ascending=False).reset_index(drop=True)
    df_res.to_csv(os.path.join(OUT_DIR, "toutes_configurations_evaluees.csv"), index=False)

    print(f"\n[3/4] {len(df_res)} configurations complètes évaluées "
          f"({(df_res['J']>-np.inf).sum()} dans les contraintes)")

    valides_finales = df_res[df_res["J"] > -np.inf]
    if len(valides_finales) == 0:
        print("  ⚠ Aucune configuration ne satisfait toutes les contraintes — "
              "relâcher les bornes ou revoir le score.")
        return df_res, None

    # CORRIGÉ : la configuration optimale FINALE est choisie uniquement
    # parmi les candidats AVEC PCM — le PCM est l'objet central du PFE, une
    # config "sans PCM" n'est pas une recommandation finale pertinente même
    # si son score J est marginalement supérieur (l'écart observé était de
    # ~0.05%, donc sans signification pratique). La config sans PCM reste
    # visible dans le tableau comparatif comme référence.
    avec_pcm_finales = valides_finales[valides_finales["pcm_pos"] != "none"]
    if len(avec_pcm_finales) == 0:
        print("  ⚠ Aucune configuration AVEC PCM ne satisfait les contraintes — "
              "la meilleure configuration SANS PCM est retenue par défaut.")
        best = valides_finales.iloc[0]
    else:
        best = avec_pcm_finales.iloc[0]
        meilleure_sans_pcm = valides_finales[valides_finales["pcm_pos"] == "none"]
        if len(meilleure_sans_pcm) and meilleure_sans_pcm.iloc[0]["J"] > best["J"]:
            ecart_pct = 100*(meilleure_sans_pcm.iloc[0]["J"] - best["J"])/best["J"]
            print(f"  ℹ Note : une config SANS PCM ({meilleure_sans_pcm.iloc[0]['config_id']}) "
                  f"a un score J légèrement supérieur (+{ecart_pct:.2f}%), mais le PCM étant "
                  f"l'objet central du PFE, la meilleure config AVEC PCM est retenue.")

    print("\n[4/4] CONFIGURATION OPTIMALE :")
    print("="*72)
    for k, v in best.items():
        print(f"  {k:<26}: {v}")
    print("="*72)
    print(f"\n  Temps total : {time.time()-t0:.1f}s")

    best.to_frame().T.to_csv(os.path.join(OUT_DIR, "configuration_optimale.csv"), index=False)
    fig_comparaison(df_res.head(15), best)
    fig_dashboard(best, df_climat)

    return df_res, best


# ══════════════════════════════════════════════════════════════════════════
# 4. FIGURES
# ══════════════════════════════════════════════════════════════════════════
PAL = PAL


def fig_comparaison(df_top15, best, nom="F1_comparaison_configurations.png"):
    """Classement des ~15 meilleures configurations complètes par score J."""
    d = df_top15.sort_values("J")
    couleurs = [PAL["red"] if cid == best["config_id"] else PAL["lblue"] for cid in d["config_id"]]
    labels = [f"{r['config_id']} n_ae={r['n_ae']}x{r['t_ae_mm']}mm {r['pcm_pos']}"
              for _, r in d.iterrows()]
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(labels, d["J"], color=couleurs)
    for y, (j, r_imp) in enumerate(zip(d["J"], d["R_imp"])):
        ax.text(j + 0.005, y, f"J={j:.3f} (R={r_imp:.1f})", va="center", fontsize=8)
    ax.set_xlabel("Score composite J [-]")
    ax.set_title("Fig.1 — Classement des configurations complètes\n"
                 "(rouge = configuration optimale retenue)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, nom), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  🖼  {nom}")


def fig_dashboard(best, df_climat, nom="F2_dashboard_optimal.png"):
    """Fiche complète de la configuration optimale — esthétique améliorée
    (fonds de section colorés, distinction claire R cadre seul / R complet)."""
    sections = [
        ("FENÊTRE", "#E3F2FD", [
            ("Dimensions", f"{SIDE_M}×{SIDE_M} m"),
            ("Vitrage ext / int", f"{best['glaz_ext']} / {best['glaz_int']}"),
            ("Aérogel", f"{best['n_ae']} × {best['t_ae_mm']:.0f} mm"),
            ("Cavités d'air", f"{best['n_air']}"),
        ]),
        ("PCM", "#FFF3E0", [
            ("Position", best["pcm_pos"]), ("Matériau", str(best["pcm_id"])),
            ("Épaisseur", f"{best['t_pcm_mm']:.0f} mm"),
            ("Capacité (1 cycle)", f"{best['E_pcm_capacite_kWh']:.2f} kWh"),
            ("Énergie annuelle (croisements réels)", f"{best['E_pcm_annuelle_kWh']:.1f} kWh/an "
             f"({best.get('croisements_pcm_an', 0):.0f} croisements/an)"),
        ]),
        ("RÉFLECTEUR", "#FCE4EC", [
            ("Produit", best["refl_nom"][:30]),
            ("Position", "Suivi solaire (dynamique)" if best.get("refl_mode")=="tracking"
             else f"Fixe : tilt={best['refl_tilt_deg']:.0f}° / azim={best['refl_azim_deg']:+.0f}°"),
            ("Nombre", f"{best['n_reflecteurs']:.0f}"),
            ("Énergie captée à la fenêtre", f"{best['Q_capte_fenetre_kWh_an']:.0f} kWh/an"),
            ("Énergie → zone", f"{best['Q_zone_kWh_an']:.0f} kWh/an"),
            ("Énergie → PCM", f"{best['Q_pcm_reflecteur_kWh_an']:.0f} kWh/an"),
        ]),
        ("CADRE", "#E8F5E9", [
            ("Matériau", best["cadre_nom"]),
            ("R cadre SEUL", f"{best['R_cadre_seul_imp']:.1f} imp."),
            ("R fenêtre COMPLÈTE (88.7% vitrage+11.3% cadre)", f"{best['R_complet_imp']:.1f} imp."),
        ]),
        ("PERFORMANCE GLOBALE", "#F3E5F5", [
            ("R centre-verre", f"{best['R_imp']:.1f} imp."),
            ("VLT", f"{best['VLT_pct']:.1f}%"), ("SHGC", f"{best['SHGC']:.2f}"),
            ("Marge condensation", f"{best['marge_cond_C']:.1f}°C"),
            ("Énergie totale captée", f"{best['energie_totale_kWh']:.0f} kWh/an"),
            ("Coût matière", f"{best['cout_CAD']:.0f} $ CAD"),
            ("Score composite J", f"{best['J']:.4f}"),
        ]),
    ]
    n_lignes_tot = sum(len(s[2]) + 1 for s in sections)
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * n_lignes_tot + 1.0))
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    y = 1.0
    dy = 1.0 / (n_lignes_tot + 1)
    for titre, couleur, lignes in sections:
        h_section = dy * (len(lignes) + 1)
        ax.add_patch(plt.Rectangle((0, y - h_section), 1, h_section, facecolor=couleur,
                                     edgecolor="none", zorder=0))
        ax.text(0.02, y - dy*0.55, titre, fontsize=11.5, fontweight="bold",
                color=PAL["blue"], va="center")
        y -= dy
        for lbl, val in lignes:
            ax.text(0.06, y - dy*0.55, lbl, fontsize=9.5, color="#333", va="center")
            ax.text(0.58, y - dy*0.55, val, fontsize=9.5, fontweight="bold",
                    color=PAL["orange"], va="center")
            y -= dy
    ax.set_title(f"Configuration optimale — {best['config_id']}", fontweight="bold", fontsize=14, pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, nom), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  🖼  {nom}")


# ══════════════════════════════════════════════════════════════════════════
# 5. RAPPORT VISUEL COMPLET DE LA CONFIGURATION FINALE
# (coupe transversale + réflecteur, tableaux de caractéristiques)
# ══════════════════════════════════════════════════════════════════════════
def fig_coupe_transversale(config_id, best, nom="F3_coupe_transversale_reflecteur.png"):
    """Schéma en coupe : réflecteur + empilement réel de la configuration
    optimale, épaisseurs à l'échelle, PCM mis en évidence."""
    configs = generate_phase2_configs()
    c = [cc for cc in configs if cc["id"] == config_id][0]
    stack = c["stack"]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_title("Coupe transversale + réflecteur — Configuration optimale",
                 fontsize=13, fontweight="bold")

    couleurs_pcm = {"NaCl": "#E65100", "SP-21": "#C62828"}
    x = 0.0
    xticks, xlabels = [], []
    for nom_c, t, k, pid in stack:
        t_mm = t * 1000
        if k is None:
            color, label = "#B3E5FC", f"Air\n{t_mm:.0f}mm"
        elif pid is not None:
            color, label = couleurs_pcm.get(pid, "#E65100"), f"PCM {pid}\n{t_mm:.0f}mm"
        elif "Verre" in nom_c:
            color, label = "#1565C0", f"Verre\n{t_mm:.0f}mm"
        else:
            color, label = "#42A5F5", f"Aérogel\n{t_mm:.0f}mm"
        ax.add_patch(plt.Rectangle((x, 0), t_mm, 100, facecolor=color, edgecolor="white", lw=1.2))
        ax.text(x + t_mm/2, 50, label, ha="center", va="center", fontsize=7.5,
                color="white", fontweight="bold", rotation=90 if t_mm < 15 else 0)
        xticks.append(x + t_mm/2); xlabels.append(f"{t_mm:.0f}mm")
        x += t_mm
    largeur_totale = x

    # Réflecteur — positionné à l'extérieur, en face du vitrage ext
    refl_x0, refl_w = -35, 8
    ax.add_patch(plt.Rectangle((refl_x0, 10), refl_w, 80, facecolor="#F9A825",
                                 edgecolor="#8A6D00", lw=1.5))
    ax.text(refl_x0 + refl_w/2, 50, "RÉFLECTEUR\n×3", ha="center", va="center",
            fontsize=8, fontweight="bold", color="#4E3B00", rotation=90)
    ax.annotate("", xy=(0, 60), xytext=(refl_x0 + refl_w, 60),
                arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=2.5))
    ax.text((refl_x0 + refl_w)/2, 68,
            ("Suivi solaire\n(dynamique)" if best.get("refl_mode")=="tracking"
             else f"tilt={best['refl_tilt_deg']:.0f}°\nazim={best['refl_azim_deg']:+.0f}°"),
            ha="center", fontsize=8, color="#B71C1C", fontweight="bold")
    ax.text((refl_x0+refl_w+0)/2, 90,
            f"{best['refl_nom']}\n{best['Q_zone_kWh_an']:.0f} kWh/an → zone",
            ha="center", fontsize=8.5, color="#B71C1C", fontweight="bold")

    ax.text(-refl_x0*0.05, -10, "Extérieur", ha="left", fontsize=10, style="italic", color="#555")
    ax.text(largeur_totale, -10, "Intérieur (zone)", ha="right", fontsize=10, style="italic", color="#555")
    ax.annotate("", xy=(largeur_totale+15, -25), xytext=(0, 105),
                arrowprops=dict(arrowstyle="->", color="#1A237E", lw=1.2, ls="--"))

    ax.set_xlim(refl_x0 - 10, largeur_totale + 25)
    ax.set_ylim(-30, 115)
    ax.set_xticks(xticks); ax.set_xticklabels(xlabels, fontsize=7.5)
    ax.set_yticks([])
    ax.set_xlabel("Épaisseur [mm]", fontsize=10)
    ax.text(largeur_totale/2, -22, f"Épaisseur totale assemblage : {largeur_totale:.0f} mm",
            ha="center", fontsize=10.5, fontweight="bold", color="#1A237E")
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, nom), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  🖼  {nom}")
    return c


def tableau_caracteristiques(config_id, best, df_climat):
    """Construit les 2 tableaux demandés : (1) caractéristiques des
    paramètres (PCM, réflecteur, vitrage, cadre), (2) bilan énergétique
    comparatif (PCM, 1 réflecteur, 3 réflecteurs, R, VLT...)."""
    configs = generate_phase2_configs()
    c = [cc for cc in configs if cc["id"] == config_id][0]

    # ── Tableau 1 : caractéristiques des paramètres ────────────────────────
    pcm_ids_uniques = sorted(set(pid for _, _, _, pid in c["stack"] if pid))
    lignes_pcm = []
    for pid in pcm_ids_uniques:
        p = PCM_CANDID[pid]
        t_pcm_mm = [t*1000 for _, t, _, pid2 in c["stack"] if pid2 == pid][0]
        nom_couche = [n for n,_,_,pid2 in c["stack"] if pid2 == pid][0].lower()
        if "ext" in nom_couche: position_lbl = "extérieure"
        elif "mid" in nom_couche: position_lbl = "milieu (entre 2 aérogels)"
        else: position_lbl = "intérieure"
        lignes_pcm.append({
            "PCM": pid, "Nom": p["nom"], "T_fusion_C": p["T_f"],
            "Capacite_latente_dH_kJkg": p["dH"], "k_WmK": p["k"],
            "rho_solide_kgm3": p["rho_s"], "rho_liquide_kgm3": p["rho_l"],
            "Transparent": p["transp"], "Prix_CAD_kg": p["prix"],
            "Epaisseur_mm": t_pcm_mm, "Position": position_lbl,
        })
    df_pcm = pd.DataFrame(lignes_pcm)

    refl = REFLECTEUR_DB[best["refl_id"]]
    df_refl = pd.DataFrame([{
        "Réflecteur": best["refl_nom"], "Fabricant": refl["fabricant"],
        "Reflectivite_rho": refl["rho"], "Facteur_geometrique_C": refl["C_geom"],
        "Efficacite_optique_eta": refl["eta_opt"], "Mode": best.get("refl_mode", "fixe"),
        "Tilt_deg": ("dynamique" if best.get("refl_mode")=="tracking" else best["refl_tilt_deg"]),
        "Azimut_deg": ("dynamique" if best.get("refl_mode")=="tracking" else best["refl_azim_deg"]),
        "Nombre": best["n_reflecteurs"],
        "Prix_CAD_m2": refl["prix_CAD_m2"], "T_min_C": refl["temp_min_C"],
    }])

    ge, gi = get_glazing(best["glaz_ext"]), get_glazing(best["glaz_int"])
    df_vitrage = pd.DataFrame([{
        "Position": "Extérieur", "ID": best["glaz_ext"], "Nom": ge.get("name","?"),
        "Epaisseur_mm": ge["t"]*1000, "SHGC": ge["SHGC"], "Tvis": ge["Tvis"],
        "Emissivite": ge["e"],
    }, {
        "Position": "Intérieur", "ID": best["glaz_int"], "Nom": gi.get("name","?"),
        "Epaisseur_mm": gi["t"]*1000, "SHGC": gi["SHGC"], "Tvis": gi["Tvis"],
        "Emissivite": gi["e"],
    }])

    df_cadre = pd.DataFrame([{
        "Materiau": best["cadre_nom"], "U_cadre_Wm2K": FRAME_DB[best["cadre_id"]]["U_Wm2K"],
        "R_cadre_seul_imp": round(best["R_cadre_seul_imp"], 1),
        "R_fenetre_complete_imp": round(best["R_complet_imp"], 1),
    }])

    # ── Tableau 2 : bilan énergétique comparatif ────────────────────────────
    # CORRIGÉ : climat COMPLET (8760h) utilisé directement — pas de
    # sous-échantillonnage ici (une seule configuration à évaluer, rapide
    # même sur l'année complète, ~6-40s) — évite tout besoin de facteur
    # d'échelle et donne le vrai chiffre annuel sans approximation.
    # CORRIGÉ aussi : pcm_id dynamique (best["pcm_id"]), plus de "SP-21"
    # codé en dur qui ne correspondait plus à la position PCM réelle.
    SHGC_0 = best["SHGC"]
    r0 = REFLECTEUR_DB[best["refl_id"]]
    pcm_id_reel = best["pcm_id"] if best["pcm_pos"] != "none" else None
    refl_pos = {**r0, "tilt_deg": best["refl_tilt_deg"], "azim_offset_deg": best["refl_azim_deg"]}

    Qz_1, Qp_1, Qb_1 = energie_annuelle_reflecteur(df_climat, SHGC_0, [refl_pos], pcm_id=pcm_id_reel)
    azs3 = [best["refl_azim_deg"]-20, best["refl_azim_deg"], best["refl_azim_deg"]+20]
    refls3 = [{**r0, "tilt_deg": best["refl_tilt_deg"], "azim_offset_deg": a} for a in azs3]
    Qz_3, Qp_3, Qb_3 = energie_annuelle_reflecteur(df_climat, SHGC_0, refls3, pcm_id=pcm_id_reel)

    E_pcm_annuelle = best.get("E_pcm_annuelle_kWh", 0.0)
    croisements = best.get("croisements_pcm_an", 0)

    df_energie = pd.DataFrame([
        {"Caracteristique": "R centre-verre [imp.]", "Valeur": round(best["R_imp"], 1)},
        {"Caracteristique": "R cadre SEUL [imp.]", "Valeur": round(best["R_cadre_seul_imp"], 1)},
        {"Caracteristique": "R fenêtre COMPLÈTE (88.7% vitrage + 11.3% cadre, cadre mince) [imp.]", "Valeur": round(best["R_complet_imp"], 1)},
        {"Caracteristique": "VLT [%]", "Valeur": round(best["VLT_pct"], 1)},
        {"Caracteristique": "SHGC [-]", "Valeur": round(best["SHGC"], 3)},
        {"Caracteristique": "Marge condensation [°C]", "Valeur": round(best["marge_cond_C"], 1)},
        {"Caracteristique": "Énergie CAPTÉE à la fenêtre, 1 réflecteur [kWh/an]", "Valeur": round(Qb_1, 0)},
        {"Caracteristique": "Énergie CAPTÉE à la fenêtre, 3 réflecteurs [kWh/an]", "Valeur": round(Qb_3, 0)},
        {"Caracteristique": "Énergie → zone, 1 réflecteur [kWh/an]", "Valeur": round(Qz_1, 0)},
        {"Caracteristique": "Énergie → zone, 3 réflecteurs [kWh/an]", "Valeur": round(Qz_3, 0)},
        {"Caracteristique": "Énergie → PCM via réflecteur, 3 réflecteurs [kWh/an]", "Valeur": round(Qp_3, 0)},
        {"Caracteristique": "Énergie PCM annuelle (croisements réels) [kWh/an]", "Valeur": round(E_pcm_annuelle, 1)},
        {"Caracteristique": "Croisements de phase PCM [/an]", "Valeur": croisements},
        {"Caracteristique": "Énergie totale captée [kWh/an]", "Valeur": round(best["energie_totale_kWh"], 0)},
        {"Caracteristique": "Coût matière [$ CAD]", "Valeur": round(best["cout_CAD"], 0)},
    ])

    for nom, df in [("T1a_caracteristiques_PCM", df_pcm), ("T1b_caracteristiques_reflecteur", df_refl),
                     ("T1c_caracteristiques_vitrage", df_vitrage), ("T1d_caracteristiques_cadre", df_cadre),
                     ("T2_bilan_energetique", df_energie)]:
        df.to_csv(os.path.join(OUT_DIR, f"{nom}.csv"), index=False)
        print(f"  📄 {nom}.csv")

    return df_pcm, df_refl, df_vitrage, df_cadre, df_energie


def _rendre_tableau(df, titre, nom_fichier):
    """Rendu d'un DataFrame en image de tableau propre (pour le mémoire)."""
    if len(df) == 0:
        fig, ax = plt.subplots(figsize=(9, 1.2)); ax.axis("off")
        ax.text(0.5, 0.5, f"{titre}\n(aucune donnée — configuration sans PCM)",
                ha="center", va="center", fontsize=10, style="italic", color="#777")
        fig.savefig(os.path.join(OUT_DIR, nom_fichier), dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  🖼  {nom_fichier} (vide)")
        return
    n_lignes = len(df)
    fig_h = max(1.2, 0.55 * (n_lignes + 1))
    fig, ax = plt.subplots(figsize=(max(9, 1.6*len(df.columns)), fig_h))
    ax.axis("off")
    t = ax.table(cellText=df.round(3).astype(str).values, colLabels=df.columns,
                  loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.9)
    for j in range(len(df.columns)):
        t[0, j].set_facecolor(PAL["blue"]); t[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(1, n_lignes + 1):
        for j in range(len(df.columns)):
            t[i, j].set_facecolor("#F5F5F5" if i % 2 == 0 else "white")
            t[i, j].set_edgecolor("#DDDDDD")
    for j in range(len(df.columns)):
        t[0, j].set_edgecolor("white")
    ax.set_title(titre, fontsize=12, fontweight="bold", pad=14, color="#1A237E")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, nom_fichier), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  🖼  {nom_fichier}")


def fig_tableaux(df_pcm, df_refl, df_vitrage, df_cadre, df_energie):
    """Génère un fichier image par tableau — plus simple à insérer un par un
    dans le mémoire qu'une planche composite."""
    _rendre_tableau(df_pcm, "Tableau 1a — Caractéristiques du PCM (par matériau/position)",
                     "F4a_tableau_pcm.png")
    _rendre_tableau(df_refl, "Tableau 1b — Caractéristiques du réflecteur",
                     "F4b_tableau_reflecteur.png")
    _rendre_tableau(df_vitrage, "Tableau 1c — Caractéristiques du vitrage",
                     "F4c_tableau_vitrage.png")
    _rendre_tableau(df_cadre, "Tableau 1d — Caractéristiques du cadre",
                     "F4d_tableau_cadre.png")
    _rendre_tableau(df_energie, "Tableau 2 — Bilan énergétique et performance globale",
                     "F4e_tableau_energie.png")


# (bloc "if __name__ == '__main__'" retire -- optimiser() est appelee explicitement plus bas, dans sa propre cellule)


# ══════════════════════════════════════════════════════════════════════════
# AJOUTÉ (demande utilisatrice) : ÉTUDE MULTI-RÉFLECTEURS EN MODE SUIVI
# SOLAIRE (TRACKING) — N=1 à 5, sur la configuration optimale trouvée
# ══════════════════════════════════════════════════════════════════════════

def etude_multi_tracking(config_optimale, df_climat=None, echantillon=20,
                           alt_target_deg=50.9, azim_target_deg=0.0):
    """
    Pour la configuration optimale (fenêtre + PCM + réflecteur trouvés par
    optimiser()), calcule l'énergie utile (zone + PCM) pour N=1 à 5
    réflecteurs IDENTIQUES en mode SUIVI SOLAIRE (héliostat, orientation
    recalculée chaque heure — cf. orientation_heliostat() dans
    solar_reflector.py). Génère 1 figure comparant fixe vs tracking pour
    chaque N.

    echantillon : pas d'échantillonnage climat (1=complet/lent, 20=rapide).
    """
    if df_climat is None:
        df_climat, year = load_climat()
    df_test = df_climat.iloc[::echantillon]
    facteur = len(df_climat) / len(df_test)

    refl_id = config_optimale["refl_id"]
    refl_base = REFLECTEUR_DB[refl_id]
    SHGC_0 = config_optimale["SHGC"]
    pcm_id = config_optimale["pcm_id"]

    # CORRIGÉ (cohérence) : si la config optimale a été trouvée en mode
    # tracking, refl_tilt_deg/refl_azim_deg sont des valeurs de substitution
    # (0°/0°, jamais optimisées) — les utiliser comme "position fixe" de
    # comparaison serait trompeur (pas une vraie position fixe optimale).
    # On recherche alors une vraie position fixe optimisée pour CE
    # réflecteur/SHGC, pour une comparaison fixe vs tracking équitable.
    if config_optimale.get("refl_mode") == "tracking":
        print("Config source en mode tracking — recherche d'une position fixe "
              "optimisée pour une comparaison équitable...")
        best_fixe_tmp = meilleur_reflecteur(df_test, SHGC_0, pcm_id=pcm_id, mode="fixe")
        tilt_fixe, azim_fixe = best_fixe_tmp["tilt_deg"], best_fixe_tmp["azim_deg"]
    else:
        tilt_fixe = config_optimale["refl_tilt_deg"]
        azim_fixe = config_optimale["refl_azim_deg"]

    print(f"Réflecteur : {refl_id} | SHGC fenêtre : {SHGC_0:.3f} | PCM : {pcm_id}")
    print(f"{'N':>3s} {'FIXE (kWh/an)':>16s} {'TRACKING (kWh/an)':>19s} {'Gain tracking':>15s}")

    resultats = []
    for n in range(1, 6):
        refls_fixe = [{**refl_base, "tilt_deg": tilt_fixe, "azim_offset_deg": azim_fixe} for _ in range(n)]
        Qz_f, Qp_f, _ = energie_annuelle_reflecteur(df_test, SHGC_0, refls_fixe, pcm_id=pcm_id,
                                                       facteur_echelle=facteur, mode="fixe",
                                                       alt_target_deg=alt_target_deg,
                                                       azim_target_deg=azim_target_deg)
        refls_track = [{**refl_base, "tilt_deg": 0, "azim_offset_deg": 0} for _ in range(n)]
        Qz_t, Qp_t, _ = energie_annuelle_reflecteur(df_test, SHGC_0, refls_track, pcm_id=pcm_id,
                                                       facteur_echelle=facteur, mode="tracking",
                                                       alt_target_deg=alt_target_deg,
                                                       azim_target_deg=azim_target_deg)
        tot_fixe, tot_track = Qz_f + Qp_f, Qz_t + Qp_t
        gain_pct = 100 * (tot_track - tot_fixe) / max(tot_fixe, 1e-9)
        resultats.append({"n": n, "fixe_kWh": tot_fixe, "tracking_kWh": tot_track, "gain_pct": gain_pct})
        print(f"{n:>3d} {tot_fixe:>16.1f} {tot_track:>19.1f} {gain_pct:>14.1f}%")

    df_res = pd.DataFrame(resultats)
    df_res.to_csv(os.path.join(OUT_DIR, "multi_tracking_vs_fixe.csv"), index=False)

    setup()
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=PAL["bg"])
    x = df_res["n"]
    w = 0.35
    ax.bar(x - w/2, df_res["fixe_kWh"], w, label="Fixe", color=PAL.get("orange", "#E65100"))
    ax.bar(x + w/2, df_res["tracking_kWh"], w, label="Suivi solaire (héliostat)",
           color=PAL.get("green", "#2E7D32"))
    for xi, yf, yt in zip(x, df_res["fixe_kWh"], df_res["tracking_kWh"]):
        ax.text(xi - w/2, yf, f"{yf:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(xi + w/2, yt, f"{yt:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xlabel("Nombre de réflecteurs identiques")
    ax.set_ylabel("Énergie utile (zone + PCM) [kWh/an]")
    ax.set_title(f"Fixe vs suivi solaire — {refl_id}\nConfiguration optimale {config_optimale['config_id']}",
                 fontweight="bold")
    ax.set_xticks(list(x))
    ax.legend()
    fig.savefig(os.path.join(OUT_DIR, "F5_multi_tracking_vs_fixe.png"), dpi=150,
                bbox_inches="tight", facecolor=PAL["bg"])
    plt.close(fig)
    print(f"  🖼  F5_multi_tracking_vs_fixe.png")

    return df_res
