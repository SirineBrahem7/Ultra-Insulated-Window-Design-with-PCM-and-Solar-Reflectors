#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
frame_glazing.py — MODULE 3 : ÉPAISSEUR AÉROGEL & VALIDATION CLIMATIQUE
================================================================================
Decoupage scientifique de untitled9_CORRIGE_reflecteur.py (PFE Sirine Brahem,
MITACS Globalink 2026). Extraction automatisee par AST — copie VERBATIM,
ordre relatif d'origine preserve.

REGLE ABSOLUE (rappel) : AUCUNE equation, calcul, algorithme, commentaire,
constante ou sortie n'a ete modifie. Seul le DECOUPAGE en fichiers a change.

Ce module contient :
  - Optimisation de l'epaisseur d'aerogel (optimiser_epaisseur_aerogel)
  - 2 figures : optimum epaisseur (figEP1) et validation climat dynamique (figEP2)

Depend de : common.py (setup, _savefig_v3, dew_point)
            thermal_analysis.py (solve, transparency, rh_dynamique)
================================================================================
"""


import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from common import (
    ACH, MOIS, PAL, RH_IN_DESIGN, R_MAX, R_MIN, T_IN_DESIGN, T_OUT_DESIGN,
    V_ROOM, WIND_DESIGN, _savefig_v3, dew_point, setup
)

from thermal_analysis import (
    rh_dynamique, solve, transparency
)


def optimiser_epaisseur_aerogel(cfg_base, df_climat, refl_params=None,
                                 t_min_mm=10, t_max_mm=150, pas_mm=5,
                                 n_ae_list=None):
    """
    Cherche l'epaisseur totale d'aerogel (t_ae_mm x n_ae) qui maximise
    la performance energetique globale sur l'annee 2017 (CWEEDS).

    Critere composite (pondere) :
      Score = w_R*norm(R) + w_VLT*norm(VLT) + w_SHGC*norm(SHGC)
            + w_ER*norm(ER) + w_cond*norm(marge_cond) - w_cost*norm(cout)

    Pondérations calibrées : objectif R-40 Winnipeg (NBC Canada § 9.36)
    Conditions design : percentiles CWEEDS 2017 (T 2e, vent 90e percentile)
    """
    if n_ae_list is None:
        n_ae_list = [1, 2, 3]

    W = {'R':0.35, 'VLT':0.15, 'SHGC':0.20, 'ER':0.15, 'cond':0.10, 'cost':0.05}

    T_design   = df_climat['T_ext'].quantile(0.02)
    v_design   = df_climat['v_wind'].quantile(0.90)
    RH_design  = float(df_climat['RH_ext'].mean())
    P_design   = float(df_climat['P_atm'].mean())

    COUT_AE_CAD_m2_10mm = 160.0

    print(f'  Balayage epaisseur : {t_min_mm}-{t_max_mm} mm, pas {pas_mm} mm')
    print(f'  Conditions design  : T={T_design:.1f}C, v={v_design:.1f}m/s, '
          f'RH={RH_design:.0f}%, P={P_design:.0f}Pa')

    rows = []
    for n_ae in n_ae_list:
        for t_mm in range(t_min_mm, t_max_mm + 1, pas_mm):
            try:
                cfg_t = cfg_base.copy_with(
                    t_ae_mm=float(t_mm), n_ae=n_ae,
                    T_out=T_design, wind=v_design,
                    RH_in=RH_IN_DESIGN, P_atm=P_design)
                r   = solve(cfg_t)
                tv  = transparency(cfg_t)
                t_total = t_mm * n_ae
                marge   = r['T_surf_int'] - r['T_dew_int']
                cout    = COUT_AE_CAD_m2_10mm * (t_total / 10.0)
                rows.append({
                    'n_ae'         : n_ae,
                    't_ae_mm'      : t_mm,
                    't_total_mm'   : t_total,
                    'R_imp'        : round(r['R_win_imp'],   2),
                    'U_Wm2K'       : round(r['U_center'],    4),
                    'VLT_pct'      : round(tv['Tv_pct'],     1),
                    'SHGC'         : round(r['SHGC'],        3),
                    'ER'           : round(r['ER'],          1),
                    'T_surf_int_C' : round(r['T_surf_int'],  2),
                    'T_dew_C'      : round(r['T_dew_int'],   2),
                    'marge_cond_C' : round(marge,            3),
                    'cout_CAD_m2'  : round(cout,             0),
                    'R40_ok'       : r['in_band'],
                    'label'        : f'{n_ae}x{t_mm}mm={t_total}mm',
                })
            except Exception:
                pass

    if not rows:
        raise RuntimeError('Aucun resultat — verifier les parametres')

    df = pd.DataFrame(rows)

    def _norm(col, hi=True):
        mn, mx = df[col].min(), df[col].max()
        if mx == mn: return pd.Series([0.5]*len(df), index=df.index)
        n = (df[col] - mn) / (mx - mn)
        return n if hi else (1.0 - n)

    df['n_R']    = _norm('R_imp',        True)
    df['n_VLT']  = _norm('VLT_pct',      True)
    df['n_SHGC'] = _norm('SHGC',         True)
    df['n_ER']   = _norm('ER',           True)
    df['n_cond'] = _norm('marge_cond_C', True)
    df['n_cost'] = _norm('cout_CAD_m2',  False)

    df['score'] = (W['R']    * df['n_R']
                 + W['VLT']  * df['n_VLT']
                 + W['SHGC'] * df['n_SHGC']
                 + W['ER']   * df['n_ER']
                 + W['cond'] * df['n_cond']
                 - W['cost'] * df['n_cost'])

    df.sort_values('score', ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    best = df.iloc[0].to_dict()

    print(f'  Optimum : {best["label"]}')
    print(f'    R-value  = {best["R_imp"]:.1f}  ({"OK R-40" if best["R40_ok"] else "hors-cible"})')
    print(f'    U-value  = {best["U_Wm2K"]:.4f} W/m2K')
    print(f'    VLT      = {best["VLT_pct"]:.1f}%')
    print(f'    SHGC     = {best["SHGC"]:.3f}')
    print(f'    ER       = {best["ER"]:.1f}')
    print(f'    Marge condensation = {best["marge_cond_C"]:.2f} C')
    print(f'    Score composite    = {best["score"]:.4f}')
    return df, best

def figEP1_epaisseur_optimale(df_ep, best, cfg_base, year=2017):
    """
    Fig.EP1 — Resultats optimisation epaisseur aerogel.
    A: Score vs epaisseur totale | B: R-value vs epaisseur
    C: VLT+SHGC vs epaisseur   | D: Marge condensation
    E: Heatmap Score x n_ae x t_ae | F: Top-5 configs
    """
    setup()
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(20, 14))
    lbl_opt = best['label']
    R_opt   = best['R_imp']
    VLT_opt = best['VLT_pct']
    sc_opt  = best['score']
    fig.suptitle(
        f'Fig.EP1 — Optimisation Epaisseur Aerogel | Winnipeg {year}\n'
        f'CWEEDS dynamique T/vent/RH/P | Critere composite R+VLT+SHGC+ER-cond-cout\n'
        f'Optimum: {lbl_opt} | R={R_opt:.1f} | VLT={VLT_opt:.1f}% | Score={sc_opt:.3f}',
        fontsize=11, fontweight='bold', y=1.01)

    gs = GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.40)
    n_cols  = [PAL['orange'], PAL['blue'], PAL['green']]
    n_marks = ['o', 's', '^']

    # A — Score vs epaisseur
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor(PAL['bg'])
    for i, n in enumerate(sorted(df_ep['n_ae'].unique())):
        sub = df_ep[df_ep['n_ae']==n].sort_values('t_total_mm')
        ax_a.plot(sub['t_total_mm'], sub['score'],
                  n_marks[i]+'-', color=n_cols[i], lw=2, ms=6, label=f'{n} couche(s)')
    ax_a.axvline(best['t_total_mm'], color=PAL['red'], ls='--', lw=1.8,
                 label=f'Optimum {lbl_opt}')
    ax_a.scatter([best['t_total_mm']], [best['score']], s=180, color=PAL['red'], zorder=6)
    ax_a.set_xlabel('Epaisseur totale aerogel [mm]')
    ax_a.set_ylabel('Score composite [-]')
    ax_a.set_title('Score composite\n(plus eleve = meilleure perf. globale)')
    ax_a.legend(fontsize=8)

    # B — R-value
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor(PAL['bg'])
    for i, n in enumerate(sorted(df_ep['n_ae'].unique())):
        sub = df_ep[df_ep['n_ae']==n].sort_values('t_total_mm')
        ax_b.plot(sub['t_total_mm'], sub['R_imp'],
                  n_marks[i]+'-', color=n_cols[i], lw=2, ms=5, label=f'{n} couche(s)')
    ax_b.axhline(R_MIN, color=PAL['teal'], ls='--', lw=1.5, label=f'R-min={R_MIN:.0f}')
    ax_b.axhline(R_MAX, color=PAL['teal'], ls=':',  lw=1.5, label=f'R-max={R_MAX:.0f}')
    ax_b.axhspan(R_MIN, R_MAX, alpha=0.08, color=PAL['teal'])
    ax_b.axvline(best['t_total_mm'], color=PAL['red'], ls='--', lw=1.5)
    ax_b.set_xlabel('Epaisseur totale [mm]')
    ax_b.set_ylabel('R-value [ft2Fh/BTU]')
    ax_b.set_title('R-value vs epaisseur\n(zone verte = cible R-40)')
    ax_b.legend(fontsize=7)

    # C — VLT et SHGC
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_facecolor(PAL['bg'])
    for i, n in enumerate(sorted(df_ep['n_ae'].unique())):
        sub = df_ep[df_ep['n_ae']==n].sort_values('t_total_mm')
        ax_c.plot(sub['t_total_mm'], sub['VLT_pct'],
                  n_marks[i]+'-', color=n_cols[i], lw=2, ms=5, label=f'VLT {n}c')
        ax_c.plot(sub['t_total_mm'], sub['SHGC']*100,
                  n_marks[i]+':', color=n_cols[i], lw=1.5, ms=4, alpha=0.7,
                  label=f'SHGC*100 {n}c')
    ax_c.axhline(20, color=PAL['grey'], ls=':', lw=1.2, label='VLT min 20%')
    ax_c.axvline(best['t_total_mm'], color=PAL['red'], ls='--', lw=1.5)
    ax_c.set_xlabel('Epaisseur totale [mm]')
    ax_c.set_ylabel('VLT [%] / SHGC*100')
    ax_c.set_title('Optique : VLT et SHGC\n(baissent avec epaisseur)')
    ax_c.legend(fontsize=7, ncol=2)

    # D — Marge condensation
    ax_d = fig.add_subplot(gs[1, 0])
    ax_d.set_facecolor(PAL['bg'])
    for i, n in enumerate(sorted(df_ep['n_ae'].unique())):
        sub = df_ep[df_ep['n_ae']==n].sort_values('t_total_mm')
        ax_d.plot(sub['t_total_mm'], sub['marge_cond_C'],
                  n_marks[i]+'-', color=n_cols[i], lw=2, ms=5, label=f'{n} couche(s)')
    ax_d.axhline(0, color=PAL['red'], ls='-', lw=1.5, label='Limite condensation')
    ax_d.axhline(2, color=PAL['orange'], ls='--', lw=1.2, label='Marge securite 2C')
    ax_d.axvline(best['t_total_mm'], color=PAL['red'], ls='--', lw=1.5)
    ax_d.set_xlabel('Epaisseur totale [mm]')
    ax_d.set_ylabel('Marge T_surf - T_rosee [C]')
    ax_d.set_title('Risque condensation hiver extreme\n(T=2e percentile CWEEDS 2017)')
    ax_d.legend(fontsize=8)

    # E — Heatmap
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.set_facecolor(PAL['bg'])
    tilts_u = sorted(df_ep['t_ae_mm'].unique())
    naes_u  = sorted(df_ep['n_ae'].unique())
    mat_s   = np.zeros((len(naes_u), len(tilts_u)))
    for ri, n in enumerate(naes_u):
        for ci, t in enumerate(tilts_u):
            row_ = df_ep[(df_ep['n_ae']==n)&(df_ep['t_ae_mm']==t)]
            mat_s[ri, ci] = row_['score'].values[0] if len(row_) else 0
    im = ax_e.imshow(mat_s, cmap='YlGn', aspect='auto',
                     extent=[min(tilts_u)-2.5, max(tilts_u)+2.5,
                             min(naes_u)-0.5,  max(naes_u)+0.5])
    plt.colorbar(im, ax=ax_e, label='Score [-]', shrink=0.8)
    ax_e.scatter([best['t_ae_mm']], [best['n_ae']], s=200, color='white',
                 marker='*', zorder=10, label=f'Optimum {lbl_opt}')
    ax_e.set_xlabel('Epaisseur par couche [mm]')
    ax_e.set_ylabel('Nombre de couches n_ae')
    ax_e.set_yticks(naes_u)
    ax_e.set_title('Heatmap Score (blanc * = optimum)')
    ax_e.legend(fontsize=8)

    # F — Top-5
    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.set_facecolor(PAL['bg'])
    top5     = df_ep.head(5)
    metrics  = ['n_R','n_VLT','n_SHGC','n_ER','n_cond']
    labels_m = ['R-value','VLT','SHGC','ER','Cond.']
    x = np.arange(len(metrics)); w = 0.15
    cols_top = [PAL['red'],PAL['orange'],PAL['gold'],PAL['lblue'],PAL['grey']]
    for ti, (_, tr) in enumerate(top5.iterrows()):
        vals = [tr[m] for m in metrics]
        ax_f.bar(x + ti*w, vals, w, color=cols_top[ti], alpha=0.88,
                 label=tr['label'])
    ax_f.set_xticks(x + w*2)
    ax_f.set_xticklabels(labels_m, fontsize=9)
    ax_f.set_ylabel('Score normalise [0-1]')
    ax_f.set_title('Top 5 configurations\n(criteres normalises)')
    ax_f.legend(fontsize=7)

    _savefig_v3(fig, 'figEP1_epaisseur_optimale.png')
    return fig

def figEP2_dynamic_climate_validation(df_climat, cfg_opt, year=2017):
    """
    Fig.EP2 — Validation conditions climatiques dynamiques CWEEDS.
    A: T_ext mensuelle min/moy/max + T_dew
    B: v_wind mensuelle P10-P90
    C: RH_ext vs RH_int dynamique + T_rosee
    D: U_eff = f(v_wind) — h_ext dynamique
    """
    setup()
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    n_ae_s = cfg_opt.n_ae; t_ae_s = cfg_opt.t_ae_mm
    fig.suptitle(
        f'Fig.EP2 — Conditions Climatiques Dynamiques CWEEDS {year}\n'
        f'T / Vent / Humidite / Pression — horaires reelles\n'
        f'Config : {n_ae_s}x{t_ae_s:.0f}mm aerogel',
        fontsize=11, fontweight='bold', y=1.01)

    mois_n = np.arange(1, 13); mc = MOIS

    # A — T_ext mensuelle
    ax = axes[0, 0]; ax.set_facecolor(PAL['bg'])
    T_min  = [df_climat[df_climat['Month']==m]['T_ext'].min()  for m in mois_n]
    T_moy  = [df_climat[df_climat['Month']==m]['T_ext'].mean() for m in mois_n]
    T_max  = [df_climat[df_climat['Month']==m]['T_ext'].max()  for m in mois_n]
    T_dew_m = [dew_point(
        float(df_climat[df_climat['Month']==m]['T_ext'].mean()),
        float(df_climat[df_climat['Month']==m]['RH_ext'].mean())) for m in mois_n]
    ax.fill_between(mois_n, T_min, T_max, alpha=0.18, color=PAL['blue'], label='Plage T_ext')
    ax.plot(mois_n, T_moy, 'o-', color=PAL['blue'], lw=2.2, ms=6, label='T_ext moy')
    ax.plot(mois_n, T_min, 'v:', color=PAL['blue'], lw=1.3, alpha=0.7, label='T_ext min')
    ax.plot(mois_n, T_dew_m, 's--', color=PAL['teal'], lw=1.8, ms=5, label='T_rosee moy')
    ax.axhline(T_OUT_DESIGN, color=PAL['red'], ls=':', lw=1.2, label=f'T_design={T_OUT_DESIGN}C')
    ax.set_xticks(mois_n); ax.set_xticklabels(mc, fontsize=8)
    ax.set_ylabel('Temperature [C]')
    ax.set_title('T_ext CWEEDS 2017 — dynamique\n(design=1 valeur fixe, reel=8760 valeurs)')
    ax.legend(fontsize=7)

    # B — Vent mensuel
    ax = axes[0, 1]; ax.set_facecolor(PAL['bg'])
    v_moy = [df_climat[df_climat['Month']==m]['v_wind'].mean() for m in mois_n]
    v_p90 = [df_climat[df_climat['Month']==m]['v_wind'].quantile(0.90) for m in mois_n]
    v_p10 = [df_climat[df_climat['Month']==m]['v_wind'].quantile(0.10) for m in mois_n]
    ax.fill_between(mois_n, v_p10, v_p90, alpha=0.18, color=PAL['orange'], label='P10-P90 vent')
    ax.plot(mois_n, v_moy, 'o-', color=PAL['orange'], lw=2.2, ms=6, label='Vent moy')
    ax.plot(mois_n, v_p90, '^:', color=PAL['orange'], lw=1.3, alpha=0.7, label='P90 vent')
    ax.axhline(WIND_DESIGN, color=PAL['red'], ls=':', lw=1.2, label=f'Design={WIND_DESIGN}m/s')
    ax.set_xticks(mois_n); ax.set_xticklabels(mc, fontsize=8)
    ax.set_ylabel('Vitesse vent [m/s]')
    ax.set_title('Vent CWEEDS 2017 — dynamique\n(h_ext Blasius varie heure/heure)')
    ax.legend(fontsize=7)

    # C — RH dynamique
    ax = axes[1, 0]; ax.set_facecolor(PAL['bg'])
    rh_ext_m = [df_climat[df_climat['Month']==m]['RH_ext'].mean() for m in mois_n]
    rh_int_dyn = []; rh_c = RH_IN_DESIGN
    for _, row in df_climat.iterrows():
        rh_c = rh_dynamique(float(row['T_ext']), T_IN_DESIGN,
                            float(row.get('RH_ext', 75)),
                            float(row.get('P_atm', 97000)),
                            ACH, V_ROOM, 2, rh_c)
        rh_int_dyn.append(rh_c)
    df2 = df_climat.copy(); df2['RH_int_dyn'] = rh_int_dyn
    rh_int_m   = [df2[df2['Month']==m]['RH_int_dyn'].mean() for m in mois_n]
    T_dew_int_m = [dew_point(T_IN_DESIGN, rh) for rh in rh_int_m]
    ax.plot(mois_n, rh_ext_m, 'o-', color=PAL['blue'],   lw=2, ms=6, label='RH_ext CWEEDS')
    ax.plot(mois_n, rh_int_m, 's-', color=PAL['orange'], lw=2, ms=6, label='RH_int dynamique')
    ax.axhline(RH_IN_DESIGN, color=PAL['grey'], ls=':', lw=1.2, label=f'RH design={RH_IN_DESIGN}%')
    ax2c = ax.twinx()
    ax2c.plot(mois_n, T_dew_int_m, '^--', color=PAL['teal'], lw=1.5, ms=5, label='T_rosee int.')
    ax2c.set_ylabel('T_rosee int. [C]', color=PAL['teal'])
    ax.set_xticks(mois_n); ax.set_xticklabels(mc, fontsize=8)
    ax.set_ylabel('Humidite relative [%]')
    ax.set_title('RH dynamique — ASHRAE Ch.25\n(infiltration + occupants + T_ext)')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2c.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=7)

    # D — U_eff vs vent
    ax = axes[1, 1]; ax.set_facecolor(PAL['bg'])
    v_range = np.linspace(0.5, 15.0, 50)
    cfg_d = cfg_opt.copy_with(T_out=T_OUT_DESIGN, T_in=T_IN_DESIGN)
    U_vals = [solve(cfg_d.copy_with(wind=v))['U_center'] for v in v_range]
    h_vals = [solve(cfg_d.copy_with(wind=v))['h_ext']    for v in v_range]
    ax.plot(v_range, U_vals, 'o-', color=PAL['blue'],   lw=2.2, ms=4, label='U_center [W/m2K]')
    ax2d = ax.twinx()
    ax2d.plot(v_range, h_vals, '^:', color=PAL['orange'], lw=1.8, ms=4, label='h_ext [W/m2K]')
    ax2d.set_ylabel('h_ext [W/m2K]', color=PAL['orange'])
    v_mean = float(df_climat['v_wind'].mean())
    ax.axvline(v_mean, color=PAL['teal'], ls='--', lw=1.5, label=f'Vent moy={v_mean:.1f}m/s')
    ax.axvline(WIND_DESIGN, color=PAL['red'], ls=':', lw=1.2, label=f'Design={WIND_DESIGN}m/s')
    ax.set_xlabel('Vitesse vent [m/s]')
    ax.set_ylabel('U_center [W/m2K]')
    ax.set_title('U_eff vs vent — h_ext dynamique\n(Blasius — Incropera Ch.7)')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2d.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=7)

    _savefig_v3(fig, 'figEP2_dynamic_climate_validation.png')
