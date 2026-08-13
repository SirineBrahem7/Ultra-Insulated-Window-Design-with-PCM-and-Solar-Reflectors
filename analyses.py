#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
analyses.py — SCRIPT D'EXÉCUTION (cellules d'analyse du notebook)
================================================================================
Point d'entrée du projet. Reprend, dans l'ordre, toutes les cellules
d'exécution du notebook, regroupées en 9 fonctions d'analyse orchestrées par
main().

    python3 analyses.py

Chaîne de dépendances (ordre imposé) :
    common -> thermal_analysis -> frame_glazing -> pcm_analysis
    -> solar_reflector -> main -> optimisation_configuration_optimale
    -> variables -> analyses (ce fichier)

Les imports ci-dessous déclenchent l'exécution des modules dans cet ordre
exact (chargement des bases de données, création des dossiers de sortie).
================================================================================
"""
import os

from common import (
    FRAME_DB, GLAZING_DB, OUT_DIR_V3, T_IN_DESIGN,
    air_props, dew_point, load_climat, setup,
)

from thermal_analysis import (
    WinCfg, fig01_R, fig02_R, fig05_R, fig06_R, figV2A_R, figV2B_R, figV2C_R,
    figV2E_R, solve, transparency,
)

from frame_glazing import (
    figEP1_epaisseur_optimale, figEP2_dynamic_climate_validation,
    optimiser_epaisseur_aerogel,
)

from pcm_analysis import (
    _R_tot2, _build_stack2, figP1_profils_temperature, figP2_selection_pcm,
    figP3_energie_stockage, figP4_phase2_heatmap, figP5_pareto_phase2,
    figP6_phase2_simulation, generate_phase2_configs, phase1_contraintes_pcm,
    simulate_annual_phase2,
)

from solar_reflector import (
    REFLECTEUR_DB, figMR1_comparaison_multi, figMR2_profils_T_multi,
    figMR3_positions_optimales, figR10_repartition_saisonniere_reflecteur,
    figR1_variation_parametres, figR2_heatmap_optimisation,
    figR3_gain_mensuel_comparaison, figR4_sensibilite, figR5_profils_T,
    figR6_schema_positionnement, figR7_comparaison_reflecteurs,
    figR8_dashboard_resume, figR9_energie_pcm_et_zone, figR_cadres_R_complet,
    optimisation_positionnement_realiste, simulation_annuelle_avec_reflecteur,
    variation_parametres_physiques,
)

from main import (
    bilan_reflecteur_fixe_optimal, etude_tracking_vs_fixe,
)

from optimisation_configuration_optimale import (
    etude_multi_tracking, fig_coupe_transversale, fig_tableaux, optimiser,
    tableau_caracteristiques,
)
# OUT_DIR est defini DEUX fois dans le projet (common puis optimisation_
# configuration_optimale, qui ecrase le premier) : on importe explicitement
# celui de l'optimiseur pour lever toute ambiguite.
from optimisation_configuration_optimale import OUT_DIR as OUT_DIR_OPTIM

# variables.py doit etre importe EN DERNIER : c'est lui qui fixe (et propage
# vers main.py) les parametres de conception de l'etude.
from variables import (
    ALT_TARGET_CANONIQUE, AZIM_CANONIQUE, ECHANTILLON_RAPIDE, N_AE_CANONIQUE,
    PCM_ID_CANONIQUE, PCM_POS_CANONIQUE, REFL_ID_CANONIQUE, TILT_CANONIQUE,
    T_AE_MM_CANONIQUE, T_PCM_MM_CANONIQUE,
)


def analyse_donnees_communes():
    """Section 9 — module commun : climat CWEEDS, air humide, bases de données.

    Retourne (df_climat, year), utilisés par toutes les analyses suivantes.
    """
    print("\n" + "=" * 78)
    print("[1/9] MODULE COMMUN — données partagées")
    print("=" * 78)

    df_climat, year = load_climat()
    print(f"Climat chargé : {len(df_climat)} heures, année {year}")
    print(df_climat.head())

    props = air_props(20.0)
    print("Propriétés de l'air à 20°C :", props)

    Td = dew_point(T_IN_DESIGN, 35.0)
    print(f"Point de rosée (T={T_IN_DESIGN}°C, HR=35%) : {Td:.2f} °C")

    print(GLAZING_DB.head())

    for cid, c in FRAME_DB.items():
        print(f"{cid} : {c['nom']:40s} U={c['U_Wm2K']:.2f} W/m²K")

    return df_climat, year


def analyse_thermique(df_climat, year):
    """Section 10 — analyse thermique : solveur, simulation annuelle, 8 figures.

    Retourne (cfg, r_h, refl_opt, sim_avec).
    """
    print("\n" + "=" * 78)
    print("[2/9] ANALYSE THERMIQUE")
    print("=" * 78)

    cfg = WinCfg(t_ae_mm=T_AE_MM_CANONIQUE, n_ae=N_AE_CANONIQUE)
    r_h = solve(cfg)
    tv = transparency(cfg)

    print(f"Vitrage (ext/int)   : {cfg.glaz_ext} / {cfg.glaz_int}")
    print(f"R centre-verre      : {r_h['R_win_imp']:.1f} ft²·°F·h/BTU")
    print(f"U centre-verre      : {r_h['U_center']:.4f} W/m²K")
    print(f"SHGC                : {r_h['SHGC']:.3f}")
    print(f"VLT                 : {tv['Tv_pct']:.1f} %")

    refl_opt = {**REFLECTEUR_DB[REFL_ID_CANONIQUE],
                "tilt_deg": TILT_CANONIQUE, "azim_offset_deg": AZIM_CANONIQUE}

    sim_avec = simulation_annuelle_avec_reflecteur(
        df_climat, cfg, refl_opt, alt_target_deg=ALT_TARGET_CANONIQUE)
    print("Simulation annuelle avec réflecteur : terminée (8760h)")
    print(f"Gain SANS réflecteur : {sim_avec['Q_sol_sans_W'].sum()/1000:.1f} kWh/an")
    print(f"Gain AVEC réflecteur : {sim_avec['Q_sol_avec_W'].sum()/1000:.1f} kWh/an")

    setup()
    fig01_R(r_h, refl_opt, sim_avec)
    fig02_R(r_h, refl_opt)
    fig05_R(sim_avec, year)
    fig06_R(sim_avec, r_h, year)
    figV2A_R(sim_avec, year)
    figV2B_R(sim_avec, year)
    figV2C_R(cfg, refl_opt, year)

    best_pour_fig = {"annuel": {"tilt_deg": TILT_CANONIQUE, "azim_deg": AZIM_CANONIQUE},
                     "hiver": {"tilt_deg": TILT_CANONIQUE, "azim_deg": AZIM_CANONIQUE}}
    figV2E_R(r_h, sim_avec, best_pour_fig, refl_opt, year)

    return cfg, r_h, refl_opt, sim_avec


def analyse_epaisseur_aerogel(cfg, df_climat, refl_opt):
    """Section 11 — étude de vitre : optimisation de l'épaisseur d'aérogel."""
    print("\n" + "=" * 78)
    print("[3/9] ÉPAISSEUR D'AÉROGEL")
    print("=" * 78)

    df_ep, best_ep = optimiser_epaisseur_aerogel(
        cfg, df_climat.iloc[::ECHANTILLON_RAPIDE], refl_opt)
    print("Épaisseur d'aérogel optimale :")
    for k, v in best_ep.items():
        print(f"  {k:15s}: {v}")

    figEP1_epaisseur_optimale(df_ep, best_ep, cfg)
    figEP2_dynamic_climate_validation(df_climat, cfg)

    return df_ep, best_ep


def analyse_pcm_phase1(cfg):
    """Section 12 (Phase 1) — contraintes physiques du PCM par position.

    Note du notebook : le PCM retenu est SP-22 (T_fusion = 22°C) et non
    SP-21 — vérifié empiriquement que SP-21 ne traverse jamais son point de
    fusion en position 'int' avec T_intérieur = 22°C, alors que SP-22 cycle
    réellement (168 croisements/an, ~229 kWh/an de chaleur latente exploitée,
    R préservé à 42.2).
    """
    print("\n" + "=" * 78)
    print("[4/9] PCM — PHASE 1 (contraintes physiques)")
    print("=" * 78)

    resultats_p1 = phase1_contraintes_pcm(cfg)

    figP1_profils_temperature()
    figP2_selection_pcm()
    figP3_energie_stockage()

    return resultats_p1


def analyse_pcm_phase2(df_climat, year, r_h):
    """Section 12 (Phase 2) — étude paramétrique structurée (468 configurations)
    puis vérification directe des croisements de phase du PCM canonique."""
    print("\n" + "=" * 78)
    print("[5/9] PCM — PHASE 2 (étude paramétrique)")
    print("=" * 78)

    configs_p2 = generate_phase2_configs()
    valides = [c for c in configs_p2 if c["valid"]]
    print(f"Configurations générées : {len(configs_p2)}")
    print(f"Configurations valides  : {len(valides)}")

    figP4_phase2_heatmap(configs_p2, year)
    figP5_pareto_phase2(configs_p2, year)

    avec_pcm = sorted([c for c in valides if c["pcm_id"] not in (None, "none")],
                      key=lambda c: c["score"], reverse=True)
    sans_pcm = sorted([c for c in valides if c["pcm_id"] in (None, "none")],
                      key=lambda c: c["score"], reverse=True)
    top5 = (sans_pcm[:1] + avec_pcm[:4]) if avec_pcm else valides[:5]
    # `dir()` du notebook remplacé par `globals()` : dans un script, `dir()`
    # appelé à l'intérieur d'une fonction ne liste que les noms locaux.
    # Sémantique identique (recherche du nom au niveau module).
    (figP6_simulation_top5(top5, df_climat, year)
     if "figP6_simulation_top5" in globals()
     else figP6_phase2_simulation(top5, df_climat, year))

    # Vérification directe — croisements de phase du PCM canonique
    stack_pcm_test = _build_stack2(N_AE_CANONIQUE, PCM_POS_CANONIQUE, 0, PCM_ID_CANONIQUE,
                                   t_pcm=T_PCM_MM_CANONIQUE / 1000.0,
                                   t_ae=T_AE_MM_CANONIQUE / 1000.0)
    c_pcm_test = {"stack": stack_pcm_test, "R_SI": _R_tot2(stack_pcm_test),
                  "SHGC_eff": r_h["SHGC"], "pcm_id": PCM_ID_CANONIQUE,
                  "pcm_pos": PCM_POS_CANONIQUE}
    res_pcm_test = simulate_annual_phase2(c_pcm_test, df_climat)
    print(f"Croisements PCM/an : {res_pcm_test['croisements_pcm']}")
    print(f"Énergie PCM/an     : {res_pcm_test['E_pcm_ann_Wh']/1000:.2f} kWh/an")

    return configs_p2, res_pcm_test


def analyse_reflecteur(cfg, r_h, refl_opt, sim_avec, df_climat, year):
    """Section 13.1 — positionnement, grille d'optimisation et 12 figures."""
    print("\n" + "=" * 78)
    print("[6/9] RÉFLECTEUR SOLAIRE — positionnement et figures")
    print("=" * 78)

    df_grille, best_pos = optimisation_positionnement_realiste(
        cfg, REFL_ID_CANONIQUE, df_climat.iloc[::ECHANTILLON_RAPIDE],
        alt_target_deg=ALT_TARGET_CANONIQUE,
        tilts=range(0, 91, 10), azims=range(-90, 91, 15))
    print("Position fixe optimale (cible=fenêtre) :", best_pos)
    best_pos_wrap = {"annuel": best_pos, "hiver": best_pos}

    df_var = variation_parametres_physiques(
        cfg, refl_opt, df_climat.iloc[::ECHANTILLON_RAPIDE])
    figR1_variation_parametres(df_var, year)
    figR2_heatmap_optimisation(df_grille, best_pos_wrap, year)
    figR3_gain_mensuel_comparaison(sim_avec, df_grille, cfg, df_climat, year)
    figR4_sensibilite(cfg, df_climat.iloc[::ECHANTILLON_RAPIDE], REFL_ID_CANONIQUE, year)
    figR5_profils_T(r_h, refl_opt, best_pos_wrap, year)
    figR6_schema_positionnement(best_pos_wrap, refl_opt, year)
    figR7_comparaison_reflecteurs(cfg, df_climat.iloc[::ECHANTILLON_RAPIDE],
                                  best_pos_wrap, year)
    figR8_dashboard_resume(sim_avec, best_pos_wrap, refl_opt, df_climat, year)
    figR9_energie_pcm_et_zone(sim_avec, year)
    figR10_repartition_saisonniere_reflecteur(sim_avec, year)
    figR_cadres_R_complet(r_h, year)

    return df_grille, best_pos_wrap


def analyse_multi_reflecteurs(cfg, df_climat, year):
    """Section 13.2 — multi-réflecteurs (comparaison entre produits différents)."""
    print("\n" + "=" * 78)
    print("[7/9] MULTI-RÉFLECTEURS")
    print("=" * 78)

    MULTI_REFL_IDS = list(REFLECTEUR_DB.keys())[:5]
    results_mr, pos_opt_mr = figMR1_comparaison_multi(
        cfg, MULTI_REFL_IDS, df_climat.iloc[::ECHANTILLON_RAPIDE], year)

    figMR2_profils_T_multi(cfg, pos_opt_mr, year)
    figMR3_positions_optimales(pos_opt_mr, cfg,
                               df_climat.iloc[::ECHANTILLON_RAPIDE], year)

    return results_mr, pos_opt_mr


def analyse_tracking_vs_fixe():
    """Section 13.3 — réflecteur à suivi solaire (héliostat) vs réflecteur fixe."""
    print("\n" + "=" * 78)
    print("[8/9] FIXE vs SUIVI SOLAIRE")
    print("=" * 78)

    res_track = etude_tracking_vs_fixe(refl_id=REFL_ID_CANONIQUE,
                                       alt_target_deg=ALT_TARGET_CANONIQUE,
                                       echantillon=ECHANTILLON_RAPIDE)

    res_fixe_bilan = bilan_reflecteur_fixe_optimal(
        refl_id=REFL_ID_CANONIQUE, alt_target_deg=ALT_TARGET_CANONIQUE,
        mode="fixe", echantillon_recherche=ECHANTILLON_RAPIDE)

    res_tracking_bilan = bilan_reflecteur_fixe_optimal(
        refl_id=REFL_ID_CANONIQUE, alt_target_deg=ALT_TARGET_CANONIQUE,
        mode="tracking")

    return res_track, res_fixe_bilan, res_tracking_bilan


def analyse_optimisation_globale():
    """Section 14 — optimiseur global : configuration optimale complète.

    Recherche combinatoire (fenêtre + PCM + vitrage + réflecteur + cadre),
    avec réflecteur en mode suivi solaire et cavités d'air éliminées (n_air=0).
    """
    print("\n" + "=" * 78)
    print("[9/9] OPTIMISEUR GLOBAL — configuration optimale")
    print("=" * 78)

    df_toutes, config_optimale = optimiser(
        rapide=True, n_candidats_fenetre=6, n_glazing_test=3,
        mode_reflecteur="tracking")

    print(config_optimale.to_string())

    # Rechargement du climat complet — conservé tel quel depuis le notebook
    # (les analyses précédentes travaillent sur un échantillon, les tableaux
    # finaux sur l'année complète).
    df_climat_full, _ = load_climat()
    fig_coupe_transversale(config_optimale["config_id"], config_optimale)

    tabs = tableau_caracteristiques(config_optimale["config_id"], config_optimale,
                                    df_climat_full)
    fig_tableaux(*tabs)

    df_multi = etude_multi_tracking(config_optimale, echantillon=ECHANTILLON_RAPIDE)
    print(df_multi.to_string(index=False))

    return df_toutes, config_optimale, df_multi


def lister_figures_generees():
    """Annexe — inventaire des figures produites.

    La cellule d'origine affichait les PNG via IPython.display.Image, ce qui
    n'a pas de sens hors notebook : remplacé par la liste des fichiers. Les
    chemins relatifs du notebook sont remplacés par OUT_DIR_V3 /
    OUT_DIR_OPTIM afin que l'inventaire fonctionne quel que soit le
    répertoire courant.
    """
    print("\n" + "=" * 78)
    print("ANNEXE — figures générées")
    print("=" * 78)

    for dossier in [OUT_DIR_V3, OUT_DIR_OPTIM]:
        if not os.path.exists(dossier):
            continue
        fichiers_png = sorted([f for f in os.listdir(dossier) if f.endswith(".png")])
        print(f"=== {dossier} ({len(fichiers_png)} figures) ===\n")
        for f in fichiers_png:
            print(f"  {f}")


# ==============================================================================
# BLOC D'EXÉCUTION PRINCIPAL
# ==============================================================================
def main():
    """Enchaîne les 9 analyses du notebook, dans l'ordre d'origine."""
    df_climat, year = analyse_donnees_communes()

    cfg, r_h, refl_opt, sim_avec = analyse_thermique(df_climat, year)

    analyse_epaisseur_aerogel(cfg, df_climat, refl_opt)

    analyse_pcm_phase1(cfg)
    analyse_pcm_phase2(df_climat, year, r_h)

    analyse_reflecteur(cfg, r_h, refl_opt, sim_avec, df_climat, year)
    analyse_multi_reflecteurs(cfg, df_climat, year)
    analyse_tracking_vs_fixe()

    analyse_optimisation_globale()

    lister_figures_generees()

    print("\n" + "=" * 78)
    print("TERMINÉ — résultats dans :")
    print(f"  {OUT_DIR_V3}")
    print(f"  {OUT_DIR_OPTIM}")
    print("=" * 78)


if __name__ == "__main__":
    main()
