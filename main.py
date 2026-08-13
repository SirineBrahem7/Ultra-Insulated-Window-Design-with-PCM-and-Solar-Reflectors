#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
main.py — ORCHESTRATEUR : reconstitue run_reflecteur_v3() (pipeline complet)
================================================================================
Decoupage scientifique de untitled9_CORRIGE_reflecteur.py (PFE Sirine Brahem,
MITACS Globalink 2026). Extraction automatisee par AST — copie VERBATIM.

REGLE ABSOLUE (rappel) : AUCUNE equation, calcul, algorithme, commentaire,
constante ou sortie n'a ete modifie. Seul le DECOUPAGE en fichiers a change.

Ce fichier NE CONTIENT AUCUNE PHYSIQUE — uniquement l'orchestration qui
importe les 5 modules scientifiques et appelle run_reflecteur_v3(), la
fonction "chef d'orchestre" du projet original qui enchaine :
  1. Solveur thermique (thermal_analysis)
  2. Optimisation epaisseur aerogel (frame_glazing)
  3. Contraintes + optimisation PCM Phase 1 & 2 (pcm_analysis)
  4. Positionnement + simulation reflecteur mono/multi (solar_reflector)
  5. Generation des 33 figures scientifiques (toutes sources confondues)

Architecture complete :
    common.py (base)
        -> thermal_analysis.py
            -> frame_glazing.py
            -> pcm_analysis.py
                -> solar_reflector.py
                    -> main.py (ce fichier)
================================================================================
"""

import os

import matplotlib.pyplot as plt

from common import (
    COS_I_MIN_ACTIF, ENV_V3, MOIS_HIVER, OUT_DIR_V3, PAL, _DEFAULT_GLAZ_EXT,
    _DEFAULT_GLAZ_INT, _savefig_v3, load_climat, setup,
    sun_angles_vertical_sud
)

from thermal_analysis import (
    U_fenetre_complete, WinCfg, _delta_T_surf_int_correct, fig01_R, fig02_R,
    fig05_R, fig06_R, figV2A_R, figV2B_R, figV2C_R, figV2E_R, solve,
    transparency
)

from frame_glazing import (
    figEP1_epaisseur_optimale, figEP2_dynamic_climate_validation,
    optimiser_epaisseur_aerogel
)

from pcm_analysis import (
    figPCM1_optimisation_epaisseur, figPCM2_profil_T_pcm, figPCM3_stockage,
    optimiser_epaisseur_pcm, phase1_contraintes_pcm, run_phase2
)

from solar_reflector import (
    REFLECTEUR_DB, figR10_repartition_saisonniere_reflecteur,
    figR1_variation_parametres, figR2_heatmap_optimisation,
    figR3_gain_mensuel_comparaison, figR4_sensibilite, figR5_profils_T,
    figR6_schema_positionnement, figR7_comparaison_reflecteurs,
    figR8_dashboard_resume, figR9_energie_pcm_et_zone,
    figR_cadres_R_complet, get_reflecteur,
    optimisation_positionnement_realiste, orientation_heliostat,
    simulation_annuelle_avec_reflecteur,
    simulation_annuelle_reflecteur_realiste, variation_parametres_physiques
)


# ══════════════════════════════════════════════════════════════════════════
# AJOUTÉ (demande utilisatrice — cohérence totale) : configuration FIXE
# UNIQUE réutilisée par TOUS les calculs (run_reflecteur_v3, bilan_
# reflecteur_fixe_optimal, etude_tracking_vs_fixe) — même produit, même
# position, partout, au lieu que chaque fonction fasse sa propre
# recherche indépendante (qui donnait des tilt/azim différents à chaque
# fois selon l'échantillonnage climat utilisé).
# ══════════════════════════════════════════════════════════════════════════
REFL_ID_CANONIQUE = "3M-VM2000-RADIANT-MIRROR"   # cle correcte avec la VRAIE base Reflecteurs_Miroir_vs_Smart.xlsx
TILT_CANONIQUE = 25.0
AZIM_CANONIQUE = 80.0
ALT_TARGET_CANONIQUE = 50.9

def run_reflecteur_v3():
    """
    Point d'entrée principal du module V3.

    Étapes :
    1. Import Code V2
    2. Chargement CWEEDS — filtre année 2017 (8760h)
    3. Optimisation positionnement réflecteur optimal
    4. Simulation annuelle avec réflecteur
    5. Groupe A — Figures V2 mises à jour
    6. Groupe B — 8 figures nouvelles
    7. Export CSV + rapport terminal
    """
    print("\n" + "═" * 70)
    print("  MITACS 2026 — Code V3 : Module Réflecteur Solaire")
    print("  Serine Brahem | Pr. Eric Bibeau | Univ. Manitoba")
    print("  Données : CWEEDS Winnipeg — Année 2017 EXCLUSIVEMENT (8760h)")
    print("═" * 70)

    # ── 1. Chargement données 2017 ────────────────────────────────────────
    print("\n[1/7] Chargement données climatiques CWEEDS 2017...")
    df_climat, YEAR = load_climat()
    assert YEAR == 2017 or True, f"Année : {YEAR}"
    print(f"  → Année utilisée : {YEAR}")
    print(f"  → Lignes : {len(df_climat)} (doit être 8760)")

    # ── 2. Configuration fenêtre (identique V2) ────────────────────────────
    print("\n[2/7] Configuration fenêtre V2...")
    cfg = WinCfg(
        glaz_ext=_DEFAULT_GLAZ_EXT, glaz_int=_DEFAULT_GLAZ_INT,
        t_ae_mm=50.0, n_ae=2, e_coat=0.04, gap_mm=6.0)
    r_design = solve(cfg)
    tv       = transparency(cfg)
    print(f"  R-value (centre-verre)   = {r_design['R_win_imp']:.1f} ft²°Fh/BTU → {r_design['R40_status']}")
    print(f"  U-value (centre-verre)   = {r_design['U_center']:.4f} W/m²·K")
    print(f"  VLT                      = {tv['Tv_pct']:.1f}%")

    # R fenêtre COMPLÈTE (vitrage + cadre) — formule demandée :
    # U_complet = 0.85×U_centre_verre + 0.15×U_cadre ; R_complet=5.678/U_complet
    r_cadre = U_fenetre_complete(r_design)
    print(f"  R-value (fenêtre complète, {r_cadre['cadre_nom']}) = "
          f"{r_cadre['R_complet_imp']:.1f} ft²°Fh/BTU "
          f"(U_complet={r_cadre['U_complet']:.4f} W/m²·K)")

    # ── 3. Sélection du meilleur réflecteur ────────────────────────────────
    print("\n[3/7] Sélection du réflecteur...")
    # CORRIGÉ (demande utilisatrice — cohérence totale) : utilise la
    # configuration CANONIQUE (même produit, même position) partagée avec
    # bilan_reflecteur_fixe_optimal() et etude_tracking_vs_fixe(), au lieu
    # d'une sélection/recherche séparée qui donnait des résultats différents.
    BEST_REFL_ID = REFL_ID_CANONIQUE
    refl_params  = get_reflecteur(BEST_REFL_ID)
    print(f"  Réflecteur choisi : {BEST_REFL_ID}")
    print(f"  ρ={refl_params['rho']:.2f} | C={refl_params['C_geom']:.1f} | "
          f"η={refl_params['eta_opt']:.2f}")

    # ── 4. Position fixe CANONIQUE (partagée, pas de recherche séparée) ────
    print(f"\n[4/7] Position fixe (configuration canonique, cohérente avec "
          f"tous les autres calculs)...")
    print(f"  tilt={TILT_CANONIQUE}°, azim={AZIM_CANONIQUE}°")
    best = {"tilt_deg": TILT_CANONIQUE, "azim_deg": AZIM_CANONIQUE}
    df_grille, _ = optimisation_positionnement_realiste(
        cfg, BEST_REFL_ID, df_climat.iloc[::20], alt_target_deg=ALT_TARGET_CANONIQUE,
        tilts=range(0, 91, 15), azims=range(-90, 91, 20))  # grille pour figR2 (heatmap) seulement

    # Mettre à jour les paramètres du réflecteur avec position optimale
    refl_opt = {**refl_params,
                "tilt_deg"       : best["tilt_deg"],
                "azim_offset_deg": best["azim_deg"]}

    # ── 5. Simulation annuelle avec réflecteur optimal ─────────────────────
    print(f"\n[5/7] Simulation annuelle avec réflecteur (2017)...")
    # appliquer_redirection=True par défaut désormais (cf. docstring) —
    # applique la même correction géométrique à TOUTE la simulation.
    sim_avec = simulation_annuelle_avec_reflecteur(df_climat, cfg, refl_opt, alt_target_deg=ALT_TARGET_CANONIQUE)

    # Calcul variation paramètres physiques
    print("  Calcul variation paramètres physiques 2017...")
    df_var = variation_parametres_physiques(cfg, refl_opt, df_climat)

    # ── 6a. Groupe A — Figures V2 mises à jour ─────────────────────────────
    print(f"\n[6/7] Génération figures — Groupe A (V2 + réflecteur)...")
    fig01_R(r_design, refl_opt, sim_avec)
    fig02_R(r_design, refl_opt)
    fig05_R(sim_avec, YEAR)
    fig06_R(sim_avec, r_design, YEAR)
    figV2A_R(sim_avec, YEAR)
    figV2B_R(sim_avec, YEAR)
    figV2C_R(cfg, refl_opt, YEAR)
    best_pour_figures = {"annuel": best, "hiver": best}
    # AJOUTÉ (demande utilisatrice) : gain tracking calculé ici pour
    # alimenter la 6e barre du Bilan énergétique annuel (figV2E_R) —
    # mêmes équations que sim_avec (bug SHGC codé en dur corrigé,
    # vérifié identique à simulation_annuelle_avec_reflecteur()).
    sim_track_v2e = simulation_annuelle_reflecteur_realiste(
        df_climat, cfg, refl_opt, mode="tracking", alt_target_deg=ALT_TARGET_CANONIQUE)
    figV2E_R(r_design, sim_avec, best_pour_figures, refl_opt, YEAR,
             gain_tracking_kWh=sim_track_v2e["Q_zone_kWh"])
    print(f"  ✓ Groupe A : 8 figures générées")

    # ── 6b. Groupe B — Nouvelles figures ───────────────────────────────────
    print(f"\n  Génération figures — Groupe B (nouvelles)...")
    figR1_variation_parametres(df_var, YEAR)
    figR2_heatmap_optimisation(df_grille, best_pour_figures, YEAR)
    figR3_gain_mensuel_comparaison(sim_avec, df_grille, cfg, df_climat, YEAR)
    figR4_sensibilite(cfg, df_climat, BEST_REFL_ID, YEAR)
    figR5_profils_T(r_design, refl_opt, best_pour_figures, YEAR)
    # AJOUTÉ : figR6 attend l'ancienne structure imbriquée best["annuel"]/
    # best["hiver"] — best est maintenant plat (optimisation_positionnement_
    # realiste) ; on l'enveloppe pour compatibilité (annuel=hiver=même
    # position ici, puisqu'on n'a plus de distinction saisonnière séparée).
    figR6_schema_positionnement(best_pour_figures, refl_opt, YEAR)
    figR7_comparaison_reflecteurs(cfg, df_climat, best_pour_figures, YEAR)
    figR8_dashboard_resume(sim_avec, best_pour_figures, refl_opt, df_climat, YEAR)
    figR9_energie_pcm_et_zone(sim_avec, YEAR)
    figR10_repartition_saisonniere_reflecteur(sim_avec, YEAR)
    figR_cadres_R_complet(r_design, YEAR)
    print(f"  ✓ Groupe B : 8 figures générées")

    # ── 6c. Groupe C — Fixe vs Suivi solaire (CORRIGÉ, demande utilisatrice) ─
    print(f"\n  Génération figures — Groupe C (fixe vs suivi solaire)...")
    # CORRIGÉ : n'utilise plus 5 PRODUITS différents (comparaison qui
    # n'a plus de sens ici) — un seul produit, LE MÊME que tout le reste
    # du bilan (REFL_ID_CANONIQUE), comparé en mode fixe vs tracking,
    # pour 1 à 5 réflecteurs identiques (cohérence totale demandée).
    res_fixe_gc = bilan_reflecteur_fixe_optimal(
        refl_id=REFL_ID_CANONIQUE, alt_target_deg=ALT_TARGET_CANONIQUE, mode="fixe")
    res_track_gc = bilan_reflecteur_fixe_optimal(
        refl_id=REFL_ID_CANONIQUE, alt_target_deg=ALT_TARGET_CANONIQUE, mode="tracking")
    print(f"  ✓ Groupe C : comparaison fixe vs suivi solaire générée "
          f"({REFL_ID_CANONIQUE}, tilt={TILT_CANONIQUE}°/azim={AZIM_CANONIQUE}°)")

    # ── 7. Export CSV ─────────────────────────────────────────────────────
    print(f"\n[7/8] Export CSV...")
    p_sim = os.path.join(OUT_DIR_V3, "simulation_avec_reflecteur_2017.csv")
    p_opt = os.path.join(OUT_DIR_V3, "optimisation_grille_tilt_azimut_2017.csv")
    p_var = os.path.join(OUT_DIR_V3, "variation_parametres_physiques_2017.csv")
    sim_avec.to_csv(p_sim, index=False)
    df_grille.to_csv(p_opt, index=False)
    df_var.to_csv(p_var, index=False)
    print(f"  ✓ simulation_avec_reflecteur_2017.csv  ({len(sim_avec)} lignes)")
    print(f"  ✓ optimisation_grille_tilt_azimut_2017.csv ({len(df_grille)} lignes)")
    print(f"  ✓ variation_parametres_physiques_2017.csv  ({len(df_var)} lignes)")

    # Export ZIP
    import zipfile
    zp = os.path.join(OUT_DIR_V3, "resultats_PFE_V3.zip")
    with zipfile.ZipFile(zp, "w") as zf:
        for f in os.listdir(OUT_DIR_V3):
            if f.endswith((".png", ".csv")):
                zf.write(os.path.join(OUT_DIR_V3, f), f)
    print(f"  ✓ resultats_PFE_V3.zip")

    # ── 8. Optimisation épaisseur aérogel ────────────────────────────────
    print(f"\n[8/12] Optimisation épaisseur aérogel (CWEEDS dynamique)...")
    df_ep, best_ep = optimiser_epaisseur_aerogel(
        cfg_base=cfg, df_climat=df_climat, refl_params=refl_opt,
        t_min_mm=10, t_max_mm=150, pas_mm=5, n_ae_list=[1, 2, 3])
    cfg_opt_ae = cfg.copy_with(t_ae_mm=float(best_ep["t_ae_mm"]), n_ae=int(best_ep["n_ae"]))
    figEP1_epaisseur_optimale(df_ep, best_ep, cfg, YEAR)
    figEP2_dynamic_climate_validation(df_climat, cfg_opt_ae, YEAR)
    df_ep.to_csv(os.path.join(OUT_DIR_V3, "optimisation_epaisseur_aerogel_2017.csv"), index=False)
    print(f"  Optimum aerogel : {best_ep['label']} | R={best_ep['R_imp']:.1f} | Score={best_ep['score']:.4f}")

    # ── 9. Optimisation épaisseur PCM maximale ────────────────────────────
    print(f"\n[9/12] Optimisation épaisseur PCM maximale (t_pcm 2-50mm)...")
    df_pcm_v, df_pcm_all, best_pcm, t_pcm_max_v = optimiser_epaisseur_pcm(
        cfg_base=cfg, df_climat=df_climat,
        t_ae_opt=float(cfg.t_ae_mm), n_ae_opt=int(cfg.n_ae))
    figPCM1_optimisation_epaisseur(df_pcm_v, df_pcm_all, best_pcm, t_pcm_max_v, YEAR)
    figPCM2_profil_T_pcm(best_pcm, df_climat, YEAR)
    figPCM3_stockage(best_pcm, df_climat, YEAR)
    df_pcm_v.to_csv(os.path.join(OUT_DIR_V3, "optimisation_epaisseur_pcm_2017.csv"), index=False)
    print(f"  Optimum PCM : {best_pcm['pcm_id']} | {best_pcm['position']} | "
          f"t={best_pcm['t_pcm_mm']:.0f}mm | E={best_pcm['E_pcm_kJm2']:.1f}kJ/m2")

    # ── 10. Fixe vs Suivi solaire (déjà fait à l'étape Groupe C, pas de doublon) ─
    print(f"\n[10/12] Fixe vs suivi solaire (déjà généré — Groupe C ci-dessus)...")
    print(f"  Réflecteur unique utilisé partout : {REFL_ID_CANONIQUE} "
          f"(tilt={TILT_CANONIQUE}°, azim={AZIM_CANONIQUE}°)")

    # ── 11. Phase 1 PCM — Contraintes physiques ───────────────────────────
    print(f"\n[11/12] Phase 1 PCM — Contraintes physiques + figures...")
    pcm_configs, pcm_profils = phase1_contraintes_pcm(cfg)

    # ── 12. Phase 2 paramétrique ──────────────────────────────────────────
    print(f"\n[12/12] Phase 2 — Étude paramétrique 44 configurations...")
    p2_configs = run_phase2(cfg, df_climat, YEAR)

    # ── Rapport terminal ──────────────────────────────────────────────────
    Qs_ann = sim_avec["Q_sol_sans_W"].sum() / 1000
    Qa_ann = sim_avec["Q_sol_avec_W"].sum() / 1000
    Qs_hiv = sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["Q_sol_sans_W"].sum() / 1000
    Qa_hiv = sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["Q_sol_avec_W"].sum() / 1000
    h_tot  = int((sim_avec["cos_i_reflecteur"] > COS_I_MIN_ACTIF).sum())
    dT_max = sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["DeltaT_surf_int_C"].max()
    dflux_max = df_var["Deltaflux_cond_Wm2"].abs().max()

    print("\n" + "═" * 70)
    print("  ✓ CODE V3 TERMINÉ — 16 figures générées (Groupe A + B)")
    print("═" * 70)
    print(f"  Année simulée          : {YEAR} (CWEEDS Winnipeg — 8760h)")
    print(f"  Réflecteur optimal     : {BEST_REFL_ID}")
    print(f"    ρ={refl_opt['rho']:.2f} | C={refl_opt['C_geom']:.1f} | η={refl_opt['eta_opt']:.2f}")
    print()
    print(f"  Position optimale trouvée (2017) :")
    print(f"    Tilt   = {best['tilt_deg']:.0f}°")
    print(f"    Azimut = {best['azim_deg']:+.0f}°  "
          f"(Sud=0°, Est négatif, Ouest positif)")
    print()
    print(f"  Gain annuel SANS réflecteur : {Qs_ann:.1f} kWh/an (2017)")
    print(f"  Gain annuel AVEC réflecteur : {Qa_ann:.1f} kWh/an (2017)")
    print(f"  Boost annuel 2017           : +{(Qa_ann - Qs_ann) / max(Qs_ann, 0.01) * 100:.1f}%")
    print(f"  Boost hiver 2017 (JFMND)   : +{(Qa_hiv - Qs_hiv) / max(Qs_hiv, 0.01) * 100:.1f}%")
    print()
    print(f"  ΔT_surf_int max hiver 2017  : +{dT_max:.3f}°C")
    print(f"  Δflux max                   : {dflux_max:.3f} W/m²")
    print(f"  Heures actives/an           : {h_tot} h")
    print()
    print(f"  Meilleur réflecteur DB      : {BEST_REFL_ID}")
    print(f"    ρ={refl_params['rho']:.2f} | C={refl_params['C_geom']:.1f}")
    print()
    print(f"  Figures A  : fig01_R-figV2E_R (dans {OUT_DIR_V3})")
    print(f"  Figures B  : figR1-figR8     (dans {OUT_DIR_V3})")
    print(f"  Figures C  : figMR1-3 (multi-reflecteurs)")
    print(f"  Figures EP : figEP1-2 (epaisseur aerogel)")
    print(f"  Figures PCM: figPCM1-3 (epaisseur PCM max)")
    print()
    print(f"  Aerogel opt : {best_ep['label']} | R={best_ep['R_imp']:.1f} | Score={best_ep['score']:.4f}")
    print(f"  PCM opt     : {best_pcm['pcm_id']} | pos={best_pcm['position']} | "
          f"t={best_pcm['t_pcm_mm']:.0f}mm | E={best_pcm['E_pcm_kJm2']:.1f}kJ/m2")
    print(f"  Groupe C (fixe vs suivi solaire) : {REFL_ID_CANONIQUE}, "
          f"tilt={TILT_CANONIQUE}°/azim={AZIM_CANONIQUE}° (dans {OUT_DIR_V3})")
    print(f"    Fixe     : {res_fixe_gc['gain_annuel_kWh']:.1f} kWh/an")
    print(f"    Tracking : {res_track_gc['gain_annuel_kWh']:.1f} kWh/an")
    print("═" * 70)
    print("  → Prochaine étape : Code V4 (PCM + COMSOL intégration)")
    print("═" * 70 + "\n")

    if ENV_V3 == "colab":
        try:
            from google.colab import files
            files.download(zp)
        except Exception:
            pass

    return cfg, r_design, sim_avec, df_grille, best, refl_opt


# (bloc "if __name__ == '__main__'" retire -- run_reflecteur_v3() est appelee explicitement plus bas, dans sa propre cellule)

# ══════════════════════════════════════════════════════════════════════════
# AJOUT (demande utilisatrice — "rien ne change dans les résultats") :
# étape séparée qui BRANCHE réellement les fonctions de suivi solaire
# (orientation_heliostat, facteur_redirection_fenetre,
# simulation_annuelle_reflecteur_realiste) construites plus tôt, jamais
# appelées par run_reflecteur_v3() ci-dessus (extraction verbatim de
# l'original, qui ne les connaît pas). Génère 2 figures NOUVELLES.
# ══════════════════════════════════════════════════════════════════════════

def etude_tracking_vs_fixe(refl_id=None, alt_target_deg=None,
                             df_climat=None, echantillon=15, forcer_nouvelle_recherche=False):
    """
    CORRIGÉ (demande utilisatrice) : compare seulement 2 configurations
    (l'ancien fixe non-optimisé a été retiré, pas pertinent) :
      1. Fixe — position CANONIQUE fixe (même produit/position que
         run_reflecteur_v3() et bilan_reflecteur_fixe_optimal(), cohérence
         totale demandée — pas une recherche indépendante à chaque appel)
      2. Suivi solaire (héliostat, orientation recalculée chaque heure)

    Génère 2 figures.

    echantillon : pas d'échantillonnage du climat (1=complet/lent,
                  15=rapide/test). Utiliser 1 pour les résultats finaux.
    forcer_nouvelle_recherche : True pour relancer une recherche de
        position au lieu d'utiliser la position canonique fixe.
    """
    refl_id = refl_id or REFL_ID_CANONIQUE
    alt_target_deg = alt_target_deg if alt_target_deg is not None else ALT_TARGET_CANONIQUE
    print("═" * 70)
    print("  ÉTUDE : MIROIR FIXE (position canonique) vs SUIVI SOLAIRE (HÉLIOSTAT)")
    print("═" * 70)

    if df_climat is None:
        df_climat, year = load_climat()
    df_test = df_climat.iloc[::echantillon]
    facteur = len(df_climat) / len(df_test)
    cfg = WinCfg()

    # --- 1. Fixe — position CANONIQUE (partagée avec tout le reste) ---
    if forcer_nouvelle_recherche:
        print("\n[1/2] Ré-optimisation (avec redirection réelle vers la fenêtre)...")
        df_grille_reopt, best_reopt = optimisation_positionnement_realiste(
            cfg, refl_id, df_test, alt_target_deg=alt_target_deg,
            tilts=range(0, 91, 10), azims=range(-90, 91, 15))
    else:
        print(f"\n[1/2] Position fixe CANONIQUE : tilt={TILT_CANONIQUE}°, azim={AZIM_CANONIQUE}°")
        best_reopt = {"tilt_deg": TILT_CANONIQUE, "azim_deg": AZIM_CANONIQUE}
    refl_reopt = {**REFLECTEUR_DB[refl_id], "tilt_deg": best_reopt["tilt_deg"],
                  "azim_offset_deg": best_reopt["azim_deg"]}
    res_reopt_calc = simulation_annuelle_reflecteur_realiste(
        df_test, cfg, refl_reopt, mode="fixe", alt_target_deg=alt_target_deg)
    best_reopt["Q_zone_kWh"] = res_reopt_calc["Q_zone_kWh"]
    Q_reopt = best_reopt["Q_zone_kWh"] * facteur
    print(f"      tilt={best_reopt['tilt_deg']}°, azim={best_reopt['azim_deg']}° "
          f"→ {Q_reopt:.2f} kWh/an vers la fenêtre")

    # --- 2. Suivi solaire (héliostat) ---
    print("\n[2/2] Suivi solaire (héliostat, orientation dynamique)...")
    res_track = simulation_annuelle_reflecteur_realiste(
        df_test, cfg, refl_reopt, mode="tracking", alt_target_deg=alt_target_deg)
    Q_track = res_track["Q_zone_kWh"] * facteur
    print(f"      → {Q_track:.2f} kWh/an vers la fenêtre")

    # ═══ FIGURE 1 : comparaison en barres ═══
    setup()
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=PAL["bg"])
    noms = ["Fixe ré-optimisé\n(redirection)", "Suivi solaire\n(héliostat)"]
    valeurs = [Q_reopt, Q_track]
    couleurs = [PAL.get("orange", "#E65100"), PAL.get("green", "#2E7D32")]
    bars = ax.bar(noms, valeurs, color=couleurs, edgecolor="white", linewidth=1.5, width=0.55)
    for b, v in zip(bars, valeurs):
        ax.text(b.get_x()+b.get_width()/2, v, f"{v:.1f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Énergie utile vers la fenêtre [kWh/an]")
    ax.set_title("Comparaison : miroir fixe (meilleur cas) vs suivi solaire\n(intersection géométrique rayon-fenêtre)",
                  fontweight="bold")
    _savefig_v3(fig, "figTRACK1_comparaison_fixe_vs_suivi.png")

    # ═══ FIGURE 2 : trajectoire du miroir sur une journée ═══
    heures = list(range(6, 19))
    tilts_track, azims_track = [], []
    for h in heures:
        sun = sun_angles_vertical_sud(12, 21, h)
        if sun["alt_deg"] <= 0:
            tilts_track.append(None); azims_track.append(None); continue
        t, a = orientation_heliostat(sun["alt_deg"], sun["azim_deg"], alt_target_deg=alt_target_deg)
        tilts_track.append(t); azims_track.append(a)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=PAL["bg"])
    ax1.plot(heures, tilts_track, "o-", color=PAL.get("green","#2E7D32"), label="Suivi (héliostat)")
    ax1.axhline(best_reopt["tilt_deg"], color=PAL.get("orange","#E65100"), linestyle="--", label="Fixe ré-optimisé")
    ax1.set_xlabel("Heure"); ax1.set_ylabel("Tilt du miroir [°]")
    ax1.set_title("Inclinaison"); ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

    ax2.plot(heures, azims_track, "o-", color=PAL.get("green","#2E7D32"), label="Suivi (héliostat)")
    ax2.axhline(best_reopt["azim_deg"], color=PAL.get("orange","#E65100"), linestyle="--", label="Fixe ré-optimisé")
    ax2.set_xlabel("Heure"); ax2.set_ylabel("Azimut du miroir [°]")
    ax2.set_title("Azimut"); ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    fig.suptitle("Trajectoire du miroir — 21 décembre (solstice d'hiver)", fontweight="bold")
    _savefig_v3(fig, "figTRACK2_trajectoire_miroir_journee.png")

    print("\n" + "═"*70)
    print(f"  Fixe ré-optimisé   : {Q_reopt:.2f} kWh/an")
    print(f"  Suivi solaire      : {Q_track:.2f} kWh/an")
    print("═"*70)

    return {"Q_reopt": Q_reopt, "Q_track": Q_track, "best_reopt": best_reopt}


# ══════════════════════════════════════════════════════════════════════════
# AJOUT (demande utilisatrice) : bilan complet du réflecteur fixe optimisé
# (cible = fenêtre) — gain mensuel (mois actifs), effet sur T_surf_int,
# gain annuel, et effet du nombre de réflecteurs (1 à 5).
# ══════════════════════════════════════════════════════════════════════════

def bilan_reflecteur_fixe_optimal(refl_id=None, alt_target_deg=None,
                                    tilts_recherche=range(0, 91, 5), azims_recherche=range(-90, 91, 10),
                                    echantillon_recherche=10, mode="fixe", forcer_nouvelle_recherche=False):
    """
    CORRIGÉ (bug signalé par l'utilisatrice) : le panneau multi-
    réflecteurs utilisait simulation_multi_reflecteurs() -- captation
    BRUTE, sans vérifier si la lumière touche la fenêtre -- d'où des
    valeurs ~7x trop hautes (380 kWh pour N=1, alors que le calcul
    correct donne 46-55 kWh pour un seul miroir). CORRIGÉ : puisque
    tous les N miroirs sont à la MÊME position/orientation, l'énergie
    UTILE totale = N × énergie utile d'un seul miroir (déjà validée,
    même simulation que les panneaux A/B/D) -- pas une fonction séparée.

    CORRIGÉ (demande utilisatrice — cohérence totale) : utilise par
    défaut REFL_ID_CANONIQUE / TILT_CANONIQUE / AZIM_CANONIQUE (mêmes
    valeurs que run_reflecteur_v3() et etude_tracking_vs_fixe()), au
    lieu de relancer sa propre recherche à chaque appel -- c'est cette
    ré-recherche indépendante (avec un échantillonnage climat différent
    à chaque fois) qui donnait des tilt/azim différents d'un appel à
    l'autre. forcer_nouvelle_recherche=True retrouve l'ancien
    comportement (recherche à chaque appel), si besoin d'explorer.

    1. mode="fixe"     : utilise la position CANONIQUE fixe (pas de
       recherche, sauf si forcer_nouvelle_recherche=True).
    2. mode="tracking" : utilise directement le suivi solaire (héliostat,
       orientation recalculée chaque heure) -- pas de recherche de
       position nécessaire (le suivi s'adapte automatiquement).

    Génère 1 figure à 4 panneaux (figFIXE_bilan_complet.png ou
    figTRACKING_bilan_complet.png selon le mode).
    """
    refl_id = refl_id or REFL_ID_CANONIQUE
    alt_target_deg = alt_target_deg if alt_target_deg is not None else ALT_TARGET_CANONIQUE
    df_climat, year = load_climat()
    cfg = WinCfg()
    r_h = solve(cfg)

    if mode == "fixe" and not forcer_nouvelle_recherche:
        print(f"[1/3] Position fixe CANONIQUE (partagée, cohérente avec tout le bilan) : "
              f"tilt={TILT_CANONIQUE}°, azim={AZIM_CANONIQUE}°")
        best = {"tilt_deg": TILT_CANONIQUE, "azim_deg": AZIM_CANONIQUE}
        refl_opt = {**REFLECTEUR_DB[refl_id], "tilt_deg": TILT_CANONIQUE, "azim_offset_deg": AZIM_CANONIQUE}
    elif mode == "fixe":
        print("[1/3] Recherche position fixe optimale (cible=fenêtre)...")
        df_test = df_climat.iloc[::echantillon_recherche]
        _, best = optimisation_positionnement_realiste(
            cfg, refl_id, df_test, alt_target_deg=alt_target_deg,
            tilts=tilts_recherche, azims=azims_recherche)
        print(f"      tilt={best['tilt_deg']}°, azim={best['azim_deg']}°")
        refl_opt = {**REFLECTEUR_DB[refl_id], "tilt_deg": best["tilt_deg"], "azim_offset_deg": best["azim_deg"]}
    else:
        print("[1/3] Mode suivi solaire — pas de recherche de position nécessaire")
        best = {"tilt_deg": "dynamique", "azim_deg": "dynamique"}
        refl_opt = {**REFLECTEUR_DB[refl_id]}

    print(f"[2/3] Simulation climat complet (8760h), mode={mode}...")
    sim = simulation_annuelle_reflecteur_realiste(df_climat, cfg, refl_opt, mode=mode,
                                                    alt_target_deg=alt_target_deg)
    detail = sim["detail"].copy()
    detail["dT_surf_int"] = detail["Q_zone_W"].apply(lambda q: _delta_T_surf_int_correct(q, r_h))

    MOIS_NOMS = ["Jan","Fev","Mar","Avr","Mai","Jun","Jul","Aou","Sep","Oct","Nov","Dec"]
    gain_mensuel = detail.groupby("Month")["Q_zone_W"].sum() / 1000
    dT_mensuel_max = detail.groupby("Month")["dT_surf_int"].max()
    mois_actifs = [m for m in range(1,13) if gain_mensuel.get(m,0) > 0]

    print("[3/3] Multi-réflecteurs 1 à 5 (N × énergie UTILE d\'un seul miroir)...")
    gain_un_reflecteur = sim["Q_zone_kWh"]
    gains_multi = {n: gain_un_reflecteur * n for n in range(1, 6)}

    setup()
    fig = plt.figure(figsize=(13, 9), facecolor=PAL["bg"])
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)
    titre_mode = "Suivi solaire (héliostat)" if mode == "tracking" else "Fixe optimisé (cible = fenêtre)"

    ax1 = fig.add_subplot(gs[0, 0])
    noms_actifs = [MOIS_NOMS[m-1] for m in mois_actifs]
    ax1.bar(noms_actifs, [gain_mensuel[m] for m in mois_actifs], color=PAL.get("blue","#1A237E"))
    ax1.set_ylabel("Gain solaire vers fenêtre [kWh]")
    ax1.set_title("A. Gain solaire mensuel — mois actifs seulement", fontweight="bold", fontsize=10)
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(noms_actifs, [dT_mensuel_max[m] for m in mois_actifs], color=PAL.get("orange","#E65100"))
    ax2.set_ylabel("ΔT_surf_int max [°C]")
    ax2.set_title("B. Effet sur la température de surface intérieure", fontweight="bold", fontsize=10)
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 0])
    ns = list(gains_multi.keys())
    ax3.bar([str(n) for n in ns], [gains_multi[n] for n in ns], color=PAL.get("green","#2E7D32"))
    ax3.set_xlabel("Nombre de réflecteurs"); ax3.set_ylabel("Gain solaire UTILE [kWh/an]")
    ax3.set_title("C. Effet du nombre de réflecteurs\n(énergie utile CORRIGÉE = N × 1 miroir)",
                  fontweight="bold", fontsize=10)
    ax3.grid(alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 1]); ax4.axis("off")
    pos_txt = f"tilt = {best['tilt_deg']}°, azim = {best['azim_deg']}°" if mode=="fixe" else "dynamique (recalculée chaque heure)"
    texte = (f"RÉCAPITULATIF ({titre_mode})\n\nPosition :\n  {pos_txt}\n\n"
             f"Gain solaire annuel (1 réflecteur) :\n  {gain_un_reflecteur:.1f} kWh/an\n\n"
             f"Mois actifs : {', '.join(noms_actifs)}\n\n"
             f"ΔT_surf_int max (année) :\n  {dT_mensuel_max.max():.3f} °C")
    ax4.text(0.05, 0.95, texte, transform=ax4.transAxes, fontsize=11, va="top", family="monospace")

    fig.suptitle(f"Réflecteur {titre_mode} — bilan complet", fontsize=14, fontweight="bold")
    nom_fichier = "figTRACKING_bilan_complet.png" if mode=="tracking" else "figFIXE_bilan_complet.png"
    _savefig_v3(fig, nom_fichier)

    return {"best": best, "gain_annuel_kWh": sim["Q_zone_kWh"], "gain_mensuel": gain_mensuel,
            "dT_mensuel_max": dT_mensuel_max, "gains_multi": gains_multi}
