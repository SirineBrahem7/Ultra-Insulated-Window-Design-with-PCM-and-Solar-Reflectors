#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
thermal_analysis.py — MODULE 2 : ANALYSE THERMIQUE
================================================================================
Decoupage scientifique de untitled9_CORRIGE_reflecteur.py (PFE Sirine Brahem,
MITACS Globalink 2026). Extraction automatisee par AST — chaque fonction est
copiee VERBATIM depuis le fichier source, ordre relatif d'origine preserve.

REGLE ABSOLUE (rappel) : AUCUNE equation, calcul, algorithme, commentaire,
constante ou sortie n'a ete modifie. Seul le DECOUPAGE en fichiers a change.

Ce module contient :
  - Conduction / convection / rayonnement (cavites, films, resistances)
  - Solveur thermique 1D complet (classe WinCfg, fonction solve())
  - Transmission optique (Fresnel, Beer-Lambert, transparency())
  - Condensation / confort (risque_cond, rh_dynamique)
  - Gain solaire SANS reflecteur (gain_solaire_v2 — baseline)
  - R fenetre complete (vitrage + cadre, U_fenetre_complete)
  - 8 figures scientifiques (fig01_R, fig02_R, fig05_R, fig06_R,
    figV2A_R, figV2B_R, figV2C_R, figV2E_R)

Depend de : common.py (constantes, GLAZING_DB, FRAME_DB, PAL, setup, savefig,
            shgc_angulaire, sun_angles_vertical_sud, dew_point, air_props...)
================================================================================
"""

import math

import numpy as np

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from common import (
    ACH, ALPHA_GLASS_EXT, AREA, CADRE_ID_DEFAUT, CM, COS_I_MIN_ACTIF, CP_AE,
    CP_VERRE, FRAME_DB, FRAME_W, GLAZING_DB, G_GRAV, LAT_DEG, MAX_ITER,
    MOIS, MOIS_HIVER, PAL, P_ATM_NOM, RHO_AE, RHO_VERRE, RH_IN_DESIGN,
    RH_MAX_PHYSIO, RH_MIN_PHYSIO, R_AIR_CST, R_MAX, R_MIN, R_SI_TO_IMP,
    SIDE_M, SIGMA, TOL_CONV, T_IN_DESIGN, T_OUT_DESIGN, WIND_DESIGN,
    _DEFAULT_GLAZ_EXT, _DEFAULT_GLAZ_INT, _savefig_v3, air_props, dew_point,
    energy_rating, get_glazing, q_pont_thermique, setup, shgc_angulaire,
    sun_angles_vertical_sud
)


def U_fenetre_complete(r_h, cadre_id=None, f_cadre=None):
    """
    U et R de la fenêtre COMPLÈTE (vitrage + cadre), pondération
    surfacique demandée :
        U_complet     = (1 - f_cadre) × U_centre_verre + f_cadre × U_cadre
        R_complet_imp = R_SI_TO_IMP / U_complet
    r_h        : dict — résultat de solve(cfg), doit contenir "U_center"
    cadre_id   : int|None — ID du cadre dans FRAME_DB (None = meilleur U)
    f_cadre    : float|None — fraction de surface occupée par le cadre.
        CORRIGÉ (audit) : dérivée par défaut de FRAME_W (déjà utilisée
        ailleurs dans le solveur thermique pour la hauteur de cavité,
        cf. resistance_cavite() — largeur de cadre = 25mm) plutôt qu'une
        valeur séparée devinée indépendamment (0.15 puis 0.113 dans les
        versions précédentes) — DEUX largeurs de cadre différentes dans
        le même code auraient été incohérentes. Une seule valeur de
        largeur de cadre (FRAME_W) pour tout le fichier maintenant :
            aire_vitree = (1.20 - 2×FRAME_W)²
            f_cadre     = (1.44 - aire_vitree) / 1.44  =  8.16% pour FRAME_W=25mm
    """
    if f_cadre is None:
        aire_vitree = (SIDE_M - 2*FRAME_W) ** 2
        f_cadre = (AREA - aire_vitree) / AREA
    cadre_id = cadre_id if cadre_id is not None else CADRE_ID_DEFAUT
    U_cadre = FRAME_DB[cadre_id]["U_Wm2K"]
    U_complet = (1 - f_cadre) * r_h["U_center"] + f_cadre * U_cadre
    return {"cadre_id": cadre_id, "cadre_nom": FRAME_DB[cadre_id]["nom"],
            "U_centre_verre": r_h["U_center"], "U_cadre": U_cadre, "f_cadre": f_cadre,
            "U_complet": U_complet, "R_complet_imp": R_SI_TO_IMP / U_complet}

def Nu_cavity(gap_m, Th_C, Tc_C, H_m):
    dT = abs(Th_C-Tc_C)
    if dT<1e-3 or gap_m<1e-4: return 1.0
    T_film = (Th_C+Tc_C)/2.0
    p = air_props(T_film)
    Ra = G_GRAV*p["beta"]*dT*gap_m**3/(p["nu"]*p["alpha"])
    if Ra<=0: return 1.0
    A  = H_m/gap_m
    Rac = 1000.0 if A>=40 else (3000.0 if A>=20 else 1500.0 if A>=10 else 1000.0)
    if Ra<Rac: return 1.0
    Nu1 = (1.0+(0.104*Ra**0.293/(1.0+(6310.0/Ra)**1.36))**3)**(1.0/3.0)
    Nu2 = 0.242*(Ra/A)**0.272
    Nu3 = 0.0605*Ra**(1.0/3.0)
    return max(1.0,Nu1,Nu2,Nu3)

def h_conv_ext(V_wind, T_surf_C, T_air_C):
    """ASHRAE HOF 2021 Ch.26 + Churchill-Bernstein — convection extérieure."""
    v   = max(float(V_wind), 0.3)  # min 0.3 m/s = calme ASHRAE
    p   = air_props((T_surf_C + T_air_C) / 2.0)
    Re  = v * SIDE_M / p["nu"]
    if Re < 5e5:
        Nu_fp = 0.664 * Re**0.5 * p["Pr"]**(1.0/3.0)
    else:
        Nu_fp = (0.037 * Re**0.8 - 871.0) * p["Pr"]**(1.0/3.0)
    h_fp = Nu_fp * p["k"] / SIDE_M
    h_ashrae = 2.8 + 3.0 * v
    return max(h_fp, h_ashrae, 2.5)

def h_conv_int(T_surf_C, T_air_C=T_IN_DESIGN):
    """Convection naturelle intérieure — surface verticale chauffée."""
    T_film = (T_surf_C+T_air_C)/2.0
    p  = air_props(T_film)
    dT = max(abs(T_air_C-T_surf_C),0.01)
    Ra = G_GRAV*p["beta"]*dT*SIDE_M**3/(p["nu"]*p["alpha"])
    if Ra<1e4:   Nu_iso = 1.0
    elif Ra<=1e9: Nu_iso = 0.56*Ra**0.25
    else:         Nu_iso = 0.13*Ra**(1.0/3.0)
    return max(Nu_iso*p["k"]/SIDE_M, 2.0)

def h_rad_gap(eps1, eps2, T1_C, T2_C):
    T1 = T1_C+273.15; T2 = T2_C+273.15
    if abs(T1-T2)<1e-3: return 1e-6
    eps_eff = 1.0/(1.0/max(eps1,1e-4)+1.0/max(eps2,1e-4)-1.0)
    return eps_eff*SIGMA*(T1**2+T2**2)*(T1+T2)

def R_cavity(gap_m, Th_C, Tc_C, eps_h, eps_c, H_m=None):
    if H_m is None: H_m = SIDE_M-2*FRAME_W
    Nu  = Nu_cavity(gap_m,Th_C,Tc_C,H_m)
    p   = air_props((Th_C+Tc_C)/2.0)
    hc  = Nu*p["k"]/gap_m
    hr  = h_rad_gap(eps_h,eps_c,Th_C,Tc_C)
    return 1.0/max(hc+hr,0.3), hc, hr, Nu

def gain_solaire_v2(GHI, DNI, DHI, SHGC_0, month, day, hour, lat=LAT_DEG):
    """Gain solaire avec correction angulaire ISO 9050 — Duffie & Beckman §2.19."""
    GHI_ = max(float(GHI),0.0); DNI_ = max(float(DNI),0.0); DHI_ = max(float(DHI),0.0)
    tilt_r = math.pi/2.0
    ang = sun_angles_vertical_sud(month, day, hour, lat)
    cos_i = ang["cos_i"]
    SHGC_dir  = shgc_angulaire(SHGC_0, cos_i)
    SHGC_diff = shgc_angulaire(SHGC_0, 0.5075)
    I_dir  = DNI_*cos_i
    I_diff = DHI_*(1.0+math.cos(tilt_r))/2.0
    # Albédo sol saisonnier — Grenfell & Perovich JGR 2004
    # Hiver (neige): ρ≈0.7, Été (gazon): ρ≈0.2, Transition: ρ≈0.35
    mo = int(month)
    if mo in (12, 1, 2, 3):    rho_g = 0.70  # neige (Grenfell 2004)
    elif mo in (4, 11):         rho_g = 0.35  # transition neige/sol
    elif mo in (5, 10):         rho_g = 0.25  # sol humide
    else:                       rho_g = 0.20  # gazon (ASHRAE HOF 2021 Tab.14-7)
    I_gnd  = GHI_*rho_g*(1.0-math.cos(tilt_r))/2.0
    I_tot  = I_dir+I_diff+I_gnd
    Q_dir  = SHGC_dir  * I_dir  * AREA
    Q_diff = SHGC_diff * (I_diff+I_gnd) * AREA
    return Q_dir+Q_diff, I_tot, cos_i, SHGC_dir

def debord_toit(H_fenetre_m, lat_deg=LAT_DEG):
    """Débord de toit optimal Winnipeg — Duffie & Beckman §6."""
    delta_ete, delta_hiver = 23.45, -23.45
    alt_ete   = 90.0 - lat_deg + delta_ete
    alt_hiver = 90.0 - lat_deg + delta_hiver
    L_m = H_fenetre_m / math.tan(math.radians(alt_ete))
    return {"L_m":L_m, "rapport":L_m/H_fenetre_m,
            "alt_ete":alt_ete, "alt_hiver":alt_hiver, "H_m":H_fenetre_m}

def capacites_thermiques(cfg):
    """Capacité thermique C_i [J/m²·K] — Cengel §3-1."""
    gl_e = get_glazing(cfg.glaz_ext); gl_i = get_glazing(cfg.glaz_int)
    return {
        "verre_ext": RHO_VERRE * CP_VERRE * gl_e["t"],
        "aerogel"  : RHO_AE    * CP_AE    * (cfg.t_ae_mm/1000.0) * cfg.n_ae,
        "verre_int": RHO_VERRE * CP_VERRE * gl_i["t"],
    }

def rh_dynamique(T_ext, T_int, RH_ext_pct, P_atm, ACH, V_room, n_occ, RH_prev, dt=3600.0):
    """Bilan vapeur horaire — ASHRAE Fundamentals 2021 Ch.25."""
    def _pv(T): return 611.2*math.exp(17.625*T/(T+243.04))  # WMO 2018 (unifié)
    def _W(T, RH):
        pv = RH/100.0*_pv(T)
        return 0.622*pv/max(P_atm-pv, 1.0)
    def _RH(W, T):
        pv = W*P_atm/max(0.622+W, 1e-6)
        return min(100.0, max(0.0, 100.0*pv/_pv(T)))
    rho_air  = P_atm/(R_AIR_CST*(T_int+273.15))
    m_air    = rho_air*V_room
    W_ext    = _W(T_ext, RH_ext_pct)
    W_int    = _W(T_int, RH_prev)
    m_dot    = ACH*V_room*rho_air
    flux_inf = m_dot*(W_ext-W_int)
    flux_occ = n_occ * 0.050
    dW       = (flux_inf+flux_occ)/m_air*(dt/3600.0)
    W_new    = max(W_int+dW, 1e-4)
    return float(np.clip(_RH(W_new, T_int), RH_MIN_PHYSIO, RH_MAX_PHYSIO))  # CORRIGÉ [20,65%]

def risque_cond(T_surf_C, T_int_C=T_IN_DESIGN, RH_int=RH_IN_DESIGN):
    Td    = dew_point(T_int_C, RH_int)
    marge = T_surf_C - Td
    if   marge >  5.0: niveau, flag = "✓ Aucun risque",  0
    elif marge >  2.0: niveau, flag = "⚠ Risque faible", 1
    elif marge >  0.0: niveau, flag = "⚠ Risque modéré", 2
    else:              niveau, flag = "✗ CONDENSATION",  3
    return {"T_dew": Td, "marge": marge, "niveau": niveau, "flag": flag}

class WinCfg:
    def __init__(self, glaz_ext=None, glaz_int=None,
                 t_ae_mm=50.0, n_ae=2, e_coat=0.04, gap_mm=6.0,
                 T_out=T_OUT_DESIGN, T_in=T_IN_DESIGN,
                 RH_in=RH_IN_DESIGN, wind=WIND_DESIGN, P_atm=P_ATM_NOM):
        self.glaz_ext = glaz_ext if glaz_ext is not None else _DEFAULT_GLAZ_EXT
        self.glaz_int = glaz_int if glaz_int is not None else _DEFAULT_GLAZ_INT
        self.t_ae_mm=t_ae_mm;   self.n_ae=n_ae
        self.e_coat=e_coat;      self.gap_mm=gap_mm
        self.T_out=T_out;        self.T_in=T_in
        self.RH_in=RH_in;        self.wind=wind
        self.P_atm=P_atm
        for attr,gid in [("glaz_ext",self.glaz_ext),("glaz_int",self.glaz_int)]:
            if gid not in GLAZING_DB.index:
                raise ValueError(f"Vitrage '{gid}' inconnu pour '{attr}'.")
    def copy_with(self,**kwargs):
        d=self.__dict__.copy(); d.update(kwargs); return WinCfg(**d)
    def summary(self):
        gl_e=get_glazing(self.glaz_ext); gl_i=get_glazing(self.glaz_int)
        print(f"  Vitrage ext : {self.glaz_ext} ε={gl_e['e']:.2f} SHGC={gl_e['SHGC']:.2f}")
        print(f"  Vitrage int : {self.glaz_int} ε={gl_i['e']:.2f} SHGC={gl_i['SHGC']:.2f}")
        print(f"  Aérogel     : {self.n_ae}×{self.t_ae_mm:.0f}mm = {self.n_ae*self.t_ae_mm:.0f}mm total")

def solve(cfg, V_override=None):
    gl_e=get_glazing(cfg.glaz_ext); gl_i=get_glazing(cfg.glaz_int)
    wind=V_override if V_override is not None else cfg.wind
    gap=cfg.gap_mm/1000.0; t_ae=cfg.t_ae_mm/1000.0
    H_ch=SIDE_M-2*FRAME_W; k_ae=0.015
    solids=(
        [("Verre ext Low-E",gl_e["t"]/gl_e["k"],gl_e["e_ext"],gl_e["e"],gl_e["t"]*1000)]
       +[("Aérogel",t_ae/k_ae,cfg.e_coat,cfg.e_coat,cfg.t_ae_mm)]*cfg.n_ae
       +[("Verre int Low-E",gl_i["t"]/gl_i["k"],gl_i["e"],gl_i["e_ext"],gl_i["t"]*1000)]
    )
    n_s=len(solids)
    T=np.linspace(cfg.T_out,cfg.T_in,2+n_s+(n_s-1)).tolist()
    layers_out=[]
    for _it in range(MAX_ITER):
        layers_out=[]
        h_e=h_conv_ext(wind,T[1],cfg.T_out)
        layers_out.append({"name":"Film ext","mode":"film","R":1.0/h_e,"t_mm":0,"h":h_e})
        ni=1
        for ks,(nm,Rs,el,er,tmm) in enumerate(solids):
            layers_out.append({"name":nm,"mode":"cond","R":Rs,"e_l":el,"e_r":er,"t_mm":tmm})
            ni+=1
            if ks<n_s-1:
                Th=max(T[ni-1],T[ni]); Tc=min(T[ni-1],T[ni])
                R_c,hc,hr,Nu=R_cavity(gap,Th,Tc,er,solids[ks+1][2],H_ch)
                layers_out.append({"name":f"Air {cfg.gap_mm:.0f}mm","mode":"cav","R":R_c,
                                    "Nu":Nu,"hc":hc,"hr":hr,"t_mm":cfg.gap_mm})
                ni+=1
        h_i=h_conv_int(T[-2],cfg.T_in)
        layers_out.append({"name":"Film int","mode":"film","R":1.0/h_i,"t_mm":0,"h":h_i})
        R_tot=sum(l["R"] for l in layers_out)
        q=(cfg.T_in-cfg.T_out)/R_tot
        new_T=[cfg.T_out]
        for l in layers_out: new_T.append(new_T[-1]+q*l["R"])
        err=max(abs(new_T[i]-T[i]) for i in range(min(len(new_T),len(T))))
        T=new_T
        if err<TOL_CONV: break
    R_win=sum(l["R"] for l in layers_out if l["mode"]!="film")
    R_tot_=sum(l["R"] for l in layers_out)
    R_imp=R_win*R_SI_TO_IMP; R_tot_imp=R_tot_*R_SI_TO_IMP
    SHGC_win=gl_e["SHGC"]*(0.90**cfg.n_ae)
    ER_val, ER_st = energy_rating(SHGC_win, 1.0/R_tot_)
    Q_cadre_W    = q_pont_thermique(cfg.T_in, cfg.T_out)
    return {
        "converged":R_win,"R_win_SI":R_win,"R_win_imp":R_imp,
        "R_tot_SI":R_tot_,"R_tot_imp":R_tot_imp,"U_center":1.0/R_tot_,
        "in_band":R_MIN<=R_imp<=R_MAX,
        "R40_status":"✓ R-40 ATTEINT" if R_MIN<=R_imp<=R_MAX else ("INSUFFISANT" if R_imp<R_MIN else "TROP ÉLEVÉ"),
        "layers":layers_out,"T_nodes":T,"q_flux":q,"SHGC":SHGC_win,
        "T_dew_int":dew_point(cfg.T_in,cfg.RH_in),
        "T_surf_int":T[-2],"T_surf_ext":T[1],
        "h_ext":layers_out[0]["h"],"h_int":layers_out[-1]["h"],
        "ER":ER_val,"ER_status":ER_st,"Q_cadre_W":Q_cadre_W,
        "cfg":cfg,"gl_e":gl_e,"gl_i":gl_i,
        "R_film_ext": 1.0/max(layers_out[0]["h"], 1.0),
        "R_film_int": 1.0/max(layers_out[-1]["h"], 1.0),
    }

def fresnel_R(n1, n2): return ((n2-n1)/(n2+n1))**2

def beer(alpha_m, t_m): return math.exp(-alpha_m*t_m)

def tau_LE_calibrated(Tvis, n_glass, alpha, t_m):
    Ri=fresnel_R(1.0,n_glass); Ro=fresnel_R(n_glass,1.0)
    return min(Tvis/max((1-Ri)*beer(alpha,t_m)*(1-Ro),1e-6),1.0)

def transparency(cfg):
    """Transmittance visible VLT — Beer-Lambert + Fresnel (ISO 9050 §4)."""
    gl_e = get_glazing(cfg.glaz_ext); gl_i = get_glazing(cfg.glaz_int)
    AEROGEL_N=1.05; AEROGEL_TAU=0.90; AEROGEL_T=0.010
    alpha_ae=-math.log(AEROGEL_TAU)/AEROGEL_T
    tLE_e=tau_LE_calibrated(gl_e["Tvis"],gl_e["n_v"],gl_e["alpha_opt"],gl_e["t"])
    tLE_i=tau_LE_calibrated(gl_i["Tvis"],gl_i["n_v"],gl_i["alpha_opt"],gl_i["t"])
    layers_opt=(
        [("Verre ext Low-E",gl_e["n_v"],gl_e["alpha_opt"],gl_e["t"],tLE_e)]
       +[("Aérogel mono",AEROGEL_N,alpha_ae,cfg.t_ae_mm/1e3,1.0)]*cfg.n_ae
       +[("Verre int Low-E",gl_i["n_v"],gl_i["alpha_opt"],gl_i["t"],tLE_i)]
    )
    Tv, details = 1.0, []
    for nm, n, alpha, t, tLE in layers_opt:
        Ri=fresnel_R(1.0,n); Ro=fresnel_R(n,1.0); Tb=beer(alpha,t)
        tau=max((1.0-Ri)*Tb*(1.0-Ro)*tLE,0.0); Tv*=tau
        details.append({"name":nm,"n":n,"t_mm":t*1000,"tau":tau,"R_in":Ri,"R_out":Ro,"T_bulk":Tb,"tau_LE":tLE})
    return {"Tv":Tv,"Tv_pct":Tv*100,"layers":details}

def _delta_T_surf_int_correct(dQ_refl, r_h):
    """
    ΔT_surf_int physiquement correct dû au réflecteur.

    Le réflecteur augmente Q_incident. Seule la fraction ABSORBÉE par le
    verre ext (α≈5%) chauffe la surface. Cette chaleur se répartit selon
    les résistances : ~99% vers ext (R_ext faible), ~1% vers int (R_win élevé).

    dT = (dQ/A) × α_glass × R_ext/(R_ext+R_win) × R_win
    Résultat : 0.001 à 0.8°C max (physiquement réaliste)
    Réf: Incropera "Fund. HMT" 7e §3.1 — source thermique dans couche
    """
    R_ext = r_h.get("R_film_ext", 0.06)
    R_win = r_h["R_win_SI"]
    q_abs      = (dQ_refl / AREA) * ALPHA_GLASS_EXT
    frac_to_int = R_ext / (R_ext + R_win) if (R_ext + R_win) > 0 else 0.0
    q_to_int    = q_abs * frac_to_int
    dT          = q_to_int * R_win
    return float(np.clip(dT, 0.0, 2.0))

def fig01_R(r_design, refl_params, sim_avec):
    """
    Fig01_R — Structure thermique avec flèche réflecteur.
    Reprend fig01 du V2, ajoute une flèche montrant le flux amplifié.
    """
    setup()
    layers = r_design["layers"]
    gl_e   = r_design["gl_e"]
    gl_i   = r_design["gl_i"]
    cfg    = r_design["cfg"]

    fig = plt.figure(figsize=(18, 7))
    fig.suptitle(
        f"Fig.01_R — Structure Thermique | AVEC Réflecteur {refl_params['nom'][:35]}\n"
        f"ρ={refl_params['rho']:.2f} | C={refl_params['C_geom']:.1f} | η={refl_params['eta_opt']:.2f}"
        f" | tilt={refl_params['tilt_deg']:.0f}° | azim={refl_params['azim_offset_deg']:+.0f}° | Winnipeg 2017 (CWEEDS)",
        fontsize=10, fontweight="bold", y=1.01)
    gs = GridSpec(1, 3, figure=fig, wspace=0.40)
    CM = {"film": PAL["grey"], "cond": PAL["lblue"], "cav": PAL["orange"]}

    # ── Coupe transversale ────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor(PAL["bg"])
    phys = [(l["name"], l["t_mm"], CM[l["mode"]]) for l in layers if l.get("t_mm", 0) > 0]
    tot  = sum(t for _, t, _ in phys)
    ax.set_xlim(-60, tot + 20)
    ax.set_ylim(-1.5, 6.0)
    ax.set_yticks([])
    ax.set_xlabel("Épaisseur [mm]")
    ax.set_title("Coupe transversale + réflecteur")
    x = 0
    for nm, t, col in phys:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, 0.8), t, 2.5, boxstyle="round,pad=0.05",
            facecolor=col, edgecolor="white", lw=1.5, alpha=0.88))
        mid = x + t / 2
        rot = 90 if t < 10 else 0
        ax.text(mid, 2.05, nm[:10], ha="center", va="center",
                fontsize=6, fontweight="bold", color="white", rotation=rot)
        ax.text(mid, 0.45, f"{t:.0f}mm", ha="center", va="top",
                fontsize=7, color=PAL["blue"])
        x += t

    # Réflecteur à gauche (extérieur)
    ax.add_patch(mpatches.FancyBboxPatch(
        (-55, 0.9), 10, 2.3, boxstyle="round,pad=0.05",
        facecolor=PAL["gold"], edgecolor=PAL["orange"], lw=2, alpha=0.85))
    ax.text(-50, 2.05, "RÉFL.", ha="center", va="center",
            fontsize=7, fontweight="bold", color="white")
    # Flèche flux amplifié
    boost_mean = sim_avec["boost_ratio"].mean()
    ax.annotate("",
                xy=(0, 2.05), xytext=(-45, 2.05),
                arrowprops=dict(arrowstyle="->", color=PAL["orange"],
                                lw=3, mutation_scale=20))
    ax.text(-22, 2.6,
            f"×{boost_mean:.2f}\nQ×boost",
            ha="center", fontsize=8, fontweight="bold",
            color=PAL["orange"],
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85))
    ax.annotate("", xy=(tot+15, 2.3), xytext=(0, -0.2),
                arrowprops=dict(arrowstyle="<->", color=PAL["blue"], lw=1.5))
    ax.text(tot / 2, -0.9, f"Épaisseur totale : {tot:.0f} mm",
            ha="center", fontsize=9, color=PAL["blue"], fontweight="bold")

    # ── Résistances ───────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(PAL["bg"])
    nms = [l["name"] for l in layers]
    Rs  = [l["R"] for l in layers]
    ax2.barh(range(len(nms)), Rs, 0.65,
             color=[CM[l["mode"]] for l in layers], edgecolor="white")
    for i, (Rv, _) in enumerate(zip(Rs, layers)):
        ax2.text(Rv + max(Rs) * 0.01, i,
                 f"{Rv:.4f} m²K/W  ({Rv/sum(Rs)*100:.1f}%)",
                 va="center", fontsize=8)
    ax2.set_yticks(range(len(nms)))
    ax2.set_yticklabels(nms, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("R [m²·K/W]")
    ax2.set_title(f"Résistances\nR_fen={r_design['R_win_imp']:.1f} ft²°Fh/BTU")

    # ── Bilan annuel 2017 avec/sans réflecteur ─────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(PAL["bg"])
    Q_sans_ann = sim_avec["Q_sol_sans_W"].sum() / 1000
    Q_avec_ann = sim_avec["Q_sol_avec_W"].sum() / 1000
    Q_pcm_ann  = sim_avec["Q_pcm_avec_W"].sum() / 1000
    vals = [Q_sans_ann, Q_avec_ann, Q_pcm_ann]
    labs = ["Gain sol.\nSANS réfl.", "Gain sol.\nAVEC réfl.", "Q_PCM\nAVEC réfl."]
    cols_ = [PAL["lblue"], PAL["orange"], PAL["gold"]]
    bars = ax3.bar(labs, vals, color=cols_, alpha=0.85, edgecolor="white", lw=0.8)
    for bar, v in zip(bars, vals):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(vals) * 0.01,
                 f"{v:.1f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    boost_glob = (Q_avec_ann - Q_sans_ann) / max(Q_sans_ann, 0.01) * 100
    ax3.set_ylabel("Énergie annuelle 2017 [kWh/an]")
    ax3.set_title(f"Bilan 2017 avec réflecteur\nBoost = +{boost_glob:.1f}%")
    _savefig_v3(fig, "fig01_R.png")

def fig02_R(r_design, refl_params):
    """
    Fig02_R — Profils T 1D avec/sans réflecteur — 5 scénarios Winnipeg 2017.
    """
    setup()
    cfg = r_design["cfg"]
    Td  = r_design["T_dew_int"]
    rho_r = refl_params["rho"]
    C_r   = refl_params["C_geom"]
    eta_r = refl_params["eta_opt"]

    scenarios = [
        (-34.7, 8.0, PAL["blue"],   "Hiver extrême (-34.7°C)"),
        (-20.0, 5.5, PAL["lblue"],  "Hiver typique (-20°C)"),
        (-5.0,  3.0, PAL["teal"],   "Début hiver (-5°C)"),
        (5.0,   2.0, PAL["green"],  "Printemps (+5°C)"),
        (25.0,  1.5, PAL["gold"],   "Été (+25°C)"),
    ]
    # Boost direct moyen (hiver midi, DNI=400 W/m²)
    boost_direct = 1.0 + rho_r * C_r * eta_r

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"Fig.02_R — Profil T 1D : SANS vs AVEC Réflecteur | 5 scénarios Winnipeg 2017\n"
        f"Réflecteur : {refl_params['nom'][:40]} | boost_dir = ×{boost_direct:.2f}",
        fontsize=11, fontweight="bold", y=1.01)

    x_lbs = ["Ext", "V_ext", "G1", "Aé1", "G2", "Aé2", "G3", "V_int", "Surf", "Int"]

    for ax_idx, ax in enumerate(axes):
        ax.set_facecolor(PAL["bg"])
        label_sfx = " (SANS réfl.)" if ax_idx == 0 else " (AVEC réfl.)"
        title_sfx = "SANS réflecteur" if ax_idx == 0 else "AVEC réflecteur"
        ax.set_title(f"Profil T — {title_sfx}\nWinnipeg 2017 (CWEEDS)", fontsize=10)

        for Te, vw, col, lbl in scenarios:
            r_sc = solve(cfg.copy_with(T_out=Te, wind=vw))
            T_nodes = r_sc["T_nodes"].copy()

            if ax_idx == 1:
                # Effet du réflecteur : gain ≈ 100W/m² en hiver midi
                # ΔT_surf_int = ΔQ × R_int / Area
                dQ_est  = (rho_r * C_r * eta_r * 0.27  # SHGC fenêtre
                           * 200 * AREA * max(0.5 + Te * 0.01, 0))
                dT_est  = dQ_est * (1.0 / max(r_sc["h_int"], 1.0)) / AREA
                dT_est  = max(0.0, min(dT_est, 5.0))   # borné physiquement
                T_nodes[-2] = T_nodes[-2] + dT_est

            ax.plot(range(len(T_nodes)), T_nodes, "o-", color=col,
                    lw=2.2, ms=7, label=lbl + label_sfx, zorder=3)

        ax.axhline(Td, color=PAL["red"], ls="--", lw=2,
                   label=f"T_rosée={Td:.1f}°C", zorder=6)
        ax.axhline(T_IN_DESIGN, color=PAL["grey"], ls=":", lw=1.2,
                   label=f"T_int={T_IN_DESIGN}°C")
        ax.fill_betweenx([-50, Td], 0, len(x_lbs) - 1,
                         alpha=0.05, color=PAL["red"], label="Zone risque cond.")
        ax.set_xticks(range(len(x_lbs)))
        ax.set_xticklabels(x_lbs, fontsize=9)
        ax.set_ylabel("Température [°C]")
        ax.set_ylim(-42, 30)
        ax.legend(fontsize=7, loc="upper left")

    _savefig_v3(fig, "fig02_R.png")

def fig05_R(sim_avec, year=2017):
    """
    Fig05_R — Flux annuels V2 avec barres gain réflecteur et ΔQ mensuel.
    """
    setup()
    m = (sim_avec.groupby("Month").agg(
        Q_cond=("Q_cond_W",      "mean"),
        Q_sans=("Q_sol_sans_W",  "mean"),
        Q_avec=("Q_sol_avec_W",  "mean"),
        Q_cadre=("Q_cadre_W",    "mean"),
        T_ext=("T_ext_C",        "mean"),
    ).reindex(range(1, 13), fill_value=0).reset_index())
    xm = np.arange(1, 13)
    w  = 0.22

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        f"Fig.05_R — Flux Thermiques Annuels AVEC Réflecteur | Winnipeg {year} (CWEEDS)",
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.40)

    # ── Flux mensuels groupés ────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    ax.set_facecolor(PAL["bg"])
    ax.bar(xm - w,    m["Q_cond"],               w, color=PAL["lblue"],  alpha=0.85,
           label="Pertes cond. [W]")
    ax.bar(xm,        m["Q_sans"],               w, color=PAL["teal"],   alpha=0.85,
           label="Gain solaire SANS réfl. [W]")
    ax.bar(xm + w,    m["Q_avec"],               w, color=PAL["orange"], alpha=0.85,
           label="Gain solaire AVEC réfl. [W]")
    delta_m = (m["Q_avec"] - m["Q_sans"]).to_numpy()
    ax.plot(xm, delta_m, "D--", color=PAL["red"], lw=2.2, ms=7,
            label="ΔQ réflecteur [W]")
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS, fontsize=9)
    ax.set_ylabel("Flux moyen [W]")
    ax.set_title(f"Flux mensuels 2017 — fenêtre {SIDE_M:.2f}m×{SIDE_M:.2f}m | AVEC réflecteur")
    ax.legend(fontsize=8, ncol=2)

    # ── ΔQ mensuel (barres) ───────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor(PAL["bg"])
    cols_d = [PAL["green"] if d > 0 else PAL["red"] for d in delta_m]
    ax2.bar(xm, delta_m, color=cols_d, alpha=0.85, edgecolor="white")
    for i, d in enumerate(delta_m):
        ax2.text(xm[i], d + (max(delta_m) * 0.03 if d >= 0 else min(delta_m) * 0.03),
                 f"{d:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax2.axhline(0, color="black", lw=1)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax2.set_ylabel("ΔQ réflecteur [W]")
    ax2.set_title(f"Gain mensuel du réflecteur 2017\n(vert = gain positif)")

    # ── Boost ratio mensuel ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(PAL["bg"])
    boost_m = (m["Q_avec"] / m["Q_sans"].replace(0, np.nan)).fillna(1.0).to_numpy()
    cols_b  = [PAL["green"] if b > 1.5 else PAL["gold"] if b > 1.1 else PAL["grey"]
               for b in boost_m]
    ax3.bar(xm, boost_m, color=cols_b, alpha=0.85, edgecolor="white")
    ax3.axhline(1.0, color=PAL["red"], ls="--", lw=2, label="Pas de boost")
    ax3.axhline(1.5, color=PAL["green"], ls=":", lw=1.5, label="Boost ×1.5")
    for i, b in enumerate(boost_m):
        ax3.text(xm[i], b + 0.01, f"×{b:.2f}", ha="center", fontsize=8)
    ax3.set_xticks(xm)
    ax3.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax3.set_ylabel("Boost ratio [-]")
    ax3.set_title(f"Boost ratio mensuel 2017")
    ax3.legend(fontsize=8)

    # ── Bilan énergétique annuel ───────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(PAL["bg"])
    Qc   = sim_avec["Q_cond_W"].sum() / 1000
    Qs_s = sim_avec["Q_sol_sans_W"].sum() / 1000
    Qs_a = sim_avec["Q_sol_avec_W"].sum() / 1000
    Qpcm = sim_avec["Q_pcm_avec_W"].sum() / 1000
    net_a = Qs_a - Qc
    vals = [Qc, Qs_s, Qs_a, Qpcm, abs(net_a)]
    labs = ["Pertes\ncond.", "Gain\nSANS réfl.", "Gain\nAVEC réfl.",
            "Q_PCM\nAVEC", "Bilan net\nAVEC"]
    cols_ = [PAL["lblue"], PAL["teal"], PAL["orange"], PAL["gold"],
             PAL["green"] if net_a > 0 else PAL["red"]]
    bars = ax4.bar(labs, vals, color=cols_, alpha=0.85, edgecolor="white", lw=0.8)
    for bar, v in zip(bars, vals):
        ax4.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(vals) * 0.01,
                 f"{v:.0f}", ha="center", va="bottom",
                 fontsize=9, fontweight="bold")
    ax4.set_ylabel("Énergie 2017 [kWh/an]")
    ax4.set_title(f"Bilan énergétique annuel 2017")

    # ── Heures actives réflecteur ──────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(PAL["bg"])
    h_act_m = [int((sim_avec[sim_avec["Month"] == mo]["cos_i_reflecteur"] > COS_I_MIN_ACTIF).sum())
               for mo in range(1, 13)]
    ax5.bar(xm, h_act_m, color=PAL["gold"], alpha=0.85, edgecolor="white")
    for i, h in enumerate(h_act_m):
        ax5.text(xm[i], h + 2, str(h), ha="center", fontsize=8)
    ax5.set_xticks(xm)
    ax5.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax5.set_ylabel("Heures actives/mois")
    ax5.set_title(f"Heures actives réflecteur 2017\n(cos_i_refl > {COS_I_MIN_ACTIF})")
    _savefig_v3(fig, "fig05_R.png")

def fig06_R(sim_avec, r_design, year=2017):
    """
    Fig06_R — Condensation : amélioration de la marge avec réflecteur.
    """
    setup()
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(
        f"Fig.06_R — Risque Condensation AVEC vs SANS Réflecteur | Winnipeg {year} (CWEEDS)",
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.40)
    cc = {0: PAL["green"], 1: PAL["gold"], 2: PAL["orange"], 3: PAL["red"]}
    lc = {0: "✓ Aucun", 1: "⚠ Faible", 2: "⚠ Modéré", 3: "✗ Cond."}
    xm = np.arange(1, 13)

    # Condensation avec réflecteur
    ax = fig.add_subplot(gs[0, :2])
    ax.set_facecolor(PAL["bg"])
    mc = (sim_avec.groupby("Month")["cond_flag"].value_counts(normalize=True)
          .unstack(fill_value=0).reindex(range(1, 13), fill_value=0))
    bot = np.zeros(12)
    for fl in sorted([c for c in mc.columns if c in cc]):
        vals = mc[fl].to_numpy() if fl in mc.columns else np.zeros(12)
        ax.bar(xm, vals * 100, bottom=bot * 100, color=cc[fl],
               label=lc[fl], edgecolor="white", lw=0.8, alpha=0.85)
        bot += vals
    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS)
    ax.set_ylabel("% des heures")
    ax.set_title(f"Risque condensation AVEC réflecteur — {year}")
    ax.text(0.02, 0.02, "★ ΔT_surf_int < 0.8°C (Incropera §3.1)\n"
            "Le réflecteur NE change PAS T_surf_int\n"
            "significativement — bénéfice = gain kWh",
            transform=ax.transAxes, fontsize=7, va="bottom",
            bbox=dict(boxstyle="round", facecolor="#E8F5E9", alpha=0.8))
    ax.legend(fontsize=9, loc="upper right")

    # Marge sans vs avec
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor(PAL["bg"])
    marge_sans_m = [sim_avec[sim_avec["Month"] == mo]["marge_cond_sans_C"].median()
                    for mo in range(1, 13)]
    marge_avec_m = [sim_avec[sim_avec["Month"] == mo]["marge_cond_avec_C"].median()
                    for mo in range(1, 13)]
    ax2.plot(xm, marge_sans_m, "s-", color=PAL["lblue"], lw=2.2, ms=7,
             label="Marge médiane SANS réfl.")
    ax2.plot(xm, marge_avec_m, "D-", color=PAL["orange"], lw=2.5, ms=8,
             label="Marge médiane AVEC réfl.")
    ax2.fill_between(xm, marge_sans_m, marge_avec_m,
                     alpha=0.18, color=PAL["green"], label="Amélioration réfl.")
    ax2.axhline(0, color=PAL["red"], ls="--", lw=2, label="Seuil condensation")
    ax2.axhline(5, color=PAL["orange"], ls=":", lw=1.5, label="Marge sécurité 5°C")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(MOIS, fontsize=8)
    ax2.set_ylabel("T_surf_int − T_rosée [°C]")
    ax2.set_title(f"Marge anti-condensation 2017")
    ax2.legend(fontsize=7)

    # ΔMarge mensuelle
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(PAL["bg"])
    delta_marge = [mv - ms for mv, ms in zip(marge_avec_m, marge_sans_m)]
    cols_dm = [PAL["green"] if d > 0 else PAL["red"] for d in delta_marge]
    ax3.bar(xm, delta_marge, color=cols_dm, alpha=0.85, edgecolor="white")
    ax3.axhline(0, color="black", lw=1)
    for i, d in enumerate(delta_marge):
        ax3.text(xm[i], d + 0.02 * max(abs(v) for v in delta_marge if v != 0),
                 f"{d:+.2f}°", ha="center", fontsize=8, fontweight="bold")
    ax3.set_xticks(xm)
    ax3.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax3.set_ylabel("Δmarge condensation [°C]")
    ax3.set_title(f"Amélioration marge 2017\n(vert = réfl. améliore)")

    # ΔT_surf_int mensuelle
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(PAL["bg"])
    dT_m = [sim_avec[sim_avec["Month"] == mo]["DeltaT_surf_int_C"].mean()
            for mo in range(1, 13)]
    ax4.bar(xm, dT_m,
            color=[PAL["orange"] if d > 0 else PAL["grey"] for d in dT_m],
            alpha=0.85, edgecolor="white")
    ax4.set_xticks(xm)
    ax4.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax4.set_ylabel("ΔT_surf_int moyen [°C]")
    ax4.set_title(f"Effet réflecteur sur T_surf_int 2017")

    # Scatter marge sans vs avec
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(PAL["bg"])
    sp = sim_avec.sample(min(3000, len(sim_avec)), random_state=42)
    ax5.scatter(sp["marge_cond_sans_C"], sp["marge_cond_avec_C"],
                alpha=0.15, s=4, color=PAL["lblue"])
    lim = max(abs(sp["marge_cond_sans_C"]).max(), abs(sp["marge_cond_avec_C"]).max())
    ax5.plot([-lim, lim], [-lim, lim], "k--", lw=1.5, alpha=0.5, label="y=x")
    ax5.axhline(0, color=PAL["red"], ls="--", lw=1.5)
    ax5.axvline(0, color=PAL["red"], ls="--", lw=1.5)
    ax5.set_xlabel("Marge SANS réfl. [°C]")
    ax5.set_ylabel("Marge AVEC réfl. [°C]")
    ax5.set_title(f"Marge condensation : effet réflecteur\n2017 (nuage horaire)")
    ax5.legend(fontsize=8)
    _savefig_v3(fig, "fig06_R.png")

def figV2A_R(sim_avec, year=2017):
    """figV2A_R — RH dynamique : impact du réflecteur (indirect)."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Fig.V2A_R — Humidité Relative & Point de Rosée : AVEC vs SANS Réflecteur\n"
        f"Winnipeg {year} (CWEEDS) — Impact indirect via ΔT_surf_int",
        fontsize=11, fontweight="bold", y=1.01)
    xm = np.arange(1, 13)

    ax = axes[0]
    ax.set_facecolor(PAL["bg"])
    rh_m = sim_avec.groupby("Month")["RH_int_pct"].mean().reindex(range(1, 13)).to_numpy()
    td_m = sim_avec.groupby("Month")["T_rosee_C"].mean().reindex(range(1, 13)).to_numpy()
    marge_sans_m = [sim_avec[sim_avec["Month"] == mo]["marge_cond_sans_C"].mean()
                    for mo in range(1, 13)]
    marge_avec_m = [sim_avec[sim_avec["Month"] == mo]["marge_cond_avec_C"].mean()
                    for mo in range(1, 13)]
    ax.plot(xm, marge_sans_m, "s-", color=PAL["lblue"], lw=2, ms=7,
            label="Marge SANS réfl.")
    ax.plot(xm, marge_avec_m, "D-", color=PAL["orange"], lw=2.5, ms=8,
            label="Marge AVEC réfl.")
    ax.fill_between(xm, marge_sans_m, marge_avec_m,
                    alpha=0.20, color=PAL["green"], label="Gain réflecteur")
    ax.axhline(0, color=PAL["red"], ls="--", lw=2)
    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS, fontsize=9)
    ax.set_ylabel("T_surf_int − T_rosée [°C]")
    ax.set_title(f"Marge anti-condensation 2017")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    ax2.set_facecolor(PAL["bg"])
    ax2.bar(xm, rh_m, color=PAL["lblue"], alpha=0.75, edgecolor="white",
            label="RH int. dynamique")
    ax2.axhline(35, color=PAL["blue"], ls="--", lw=1.5, label="35% (cible hiver)")
    ax2.axhline(50, color=PAL["orange"], ls="--", lw=1.5, label="50% (max confort)")
    ax2_r = ax2.twinx()
    ax2_r.plot(xm, td_m, "D-", color=PAL["red"], lw=2, ms=6,
               label="T°rosée moy.")
    ax2_r.set_ylabel("T°rosée [°C]", color=PAL["red"])
    ax2_r.tick_params(axis="y", labelcolor=PAL["red"])
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax2.set_ylabel("RH intérieure [%]")
    ax2.set_title(f"RH dynamique + T°rosée 2017")
    _savefig_v3(fig, "figV2A_R.png")

def figV2B_R(sim_avec, year=2017):
    """figV2B_R — Inertie thermique : 72h avec/sans réflecteur (Janvier 2017)."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(
        f"Fig.V2B_R — Inertie Thermique : Janvier 2017 — SANS vs AVEC Réflecteur\n"
        f"Winnipeg {year} (CWEEDS) — 72 premières heures de janvier",
        fontsize=11, fontweight="bold", y=1.01)

    jan = sim_avec[sim_avec["Month"] == 1].head(72).reset_index(drop=True)
    hrs = np.arange(len(jan))

    for ax_idx, ax in enumerate(axes):
        ax.set_facecolor(PAL["bg"])
        ax.fill_between(hrs, jan["T_ext_C"].values, T_IN_DESIGN,
                        where=(jan["T_ext_C"].values < T_IN_DESIGN),
                        alpha=0.07, color=PAL["blue"])
        ax.plot(hrs, jan["T_ext_C"].values, "-", color=PAL["blue"],
                lw=2.2, label="T_ext (CWEEDS 2017)")
        if ax_idx == 0:
            ax.plot(hrs, jan["T_surf_int_sans_C"].values, "-", color=PAL["lblue"],
                    lw=2.5, label="T_surf_int SANS réfl.")
            ax.set_title(f"SANS réflecteur — Janvier 2017")
        else:
            ax.plot(hrs, jan["T_surf_int_avec_C"].values, "-", color=PAL["orange"],
                    lw=2.5, label="T_surf_int AVEC réfl.")
            ax.fill_between(hrs,
                            jan["T_surf_int_sans_C"].values,
                            jan["T_surf_int_avec_C"].values,
                            alpha=0.25, color=PAL["orange"],
                            label="Gain réfl. ΔT_surf_int")
            ax.set_title(f"AVEC réflecteur — Janvier 2017")

        ax.axhline(T_IN_DESIGN, color=PAL["red"], ls="--", lw=1.5,
                   label=f"T_int={T_IN_DESIGN}°C")
        ax.axhline(0, color="black", ls="-", lw=0.4, alpha=0.3)
        ax.set_xlabel("Heure (Janvier 2017 — 72h)")
        ax.set_ylabel("Température [°C]")
        ax.set_ylim(jan["T_ext_C"].min() - 4, T_IN_DESIGN + 4)
        ax.legend(fontsize=8)

    _savefig_v3(fig, "figV2B_R.png")

def figV2C_R(cfg, refl_params, year=2017):
    """figV2C_R — SHGC angulaire avec et sans réflecteur."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Fig.V2C_R — SHGC Angulaire ISO 9050 : AVEC vs SANS Réflecteur\n"
        f"Winnipeg {year} (CWEEDS) | ρ={refl_params['rho']:.2f} | C={refl_params['C_geom']:.1f}",
        fontsize=11, fontweight="bold", y=1.01)

    gl_e   = get_glazing(cfg.glaz_ext)
    SHGC_0 = gl_e["SHGC"] * (0.90 ** cfg.n_ae)
    boost_max = 1.0 + refl_params["rho"] * refl_params["C_geom"] * refl_params["eta_opt"]

    ax = axes[0]
    ax.set_facecolor(PAL["bg"])
    theta = np.linspace(0, 89, 90)
    shgc_sans = [shgc_angulaire(SHGC_0, math.cos(math.radians(t))) for t in theta]
    shgc_avec = [shgc_angulaire(SHGC_0, math.cos(math.radians(t))) * boost_max
                 for t in theta]
    ax.plot(theta, shgc_sans, "-",  color=PAL["blue"],   lw=2.5, label=f"SANS réfl. (SHGC_0={SHGC_0:.3f})")
    ax.plot(theta, shgc_avec, "--", color=PAL["orange"],  lw=2.5, label=f"AVEC réfl. (×{boost_max:.2f})")
    ax.fill_between(theta, shgc_sans, shgc_avec, alpha=0.15, color=PAL["orange"])
    ax.axvline(60, color=PAL["red"], ls=":", lw=1.5, label="60° — chute ~16%")
    ax.set_xlabel("Angle d'incidence θ [°]")
    ax.set_ylabel("SHGC effectif [-]")
    ax.set_title(f"SHGC(θ) — ISO 9050 Rubin | {year}")
    ax.legend(fontsize=9)

    ax2 = axes[1]
    ax2.set_facecolor(PAL["bg"])
    cos_i_mois   = [sun_angles_vertical_sud(m, 15, 12)["cos_i"] for m in range(1, 13)]
    shgc_m_sans  = [shgc_angulaire(SHGC_0, c) for c in cos_i_mois]
    shgc_m_avec  = [s * boost_max for s in shgc_m_sans]
    theta_m      = [math.degrees(math.acos(max(min(c, 1), 0))) for c in cos_i_mois]
    xm = np.arange(1, 13)
    w  = 0.35
    ax2.bar(xm - w/2, shgc_m_sans, w, color=PAL["lblue"],  alpha=0.85, label="SANS réfl.")
    ax2.bar(xm + w/2, shgc_m_avec, w, color=PAL["orange"], alpha=0.85, label="AVEC réfl.")
    ax2.axhline(SHGC_0, color=PAL["grey"], ls="--", lw=1.5, label=f"SHGC_0={SHGC_0:.3f}")
    for i, (b, t) in enumerate(zip(shgc_m_avec, theta_m)):
        ax2.text(xm[i] + w/2, b + 0.003, f"{t:.0f}°", ha="center", fontsize=7)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(MOIS, fontsize=9)
    ax2.set_ylabel("SHGC effectif [-]")
    ax2.set_title(f"SHGC mensuel à midi — {year}")
    ax2.legend(fontsize=9)
    _savefig_v3(fig, "figV2C_R.png")

def figV2E_R(r_design, sim_avec, best, refl_params, year=2017, gain_tracking_kWh=None):
    """figV2E_R — Bilan complet V2 avec panneau réflecteur supplémentaire.

    AJOUTÉ (demande utilisatrice) : gain_tracking_kWh, si fourni, ajoute
    une 6e barre "Gain Tracking" au panneau Bilan énergétique annuel,
    pour comparer directement le gain du suivi solaire à celui du fixe
    (mêmes équations que simulation_annuelle_avec_reflecteur, cf.
    simulation_annuelle_reflecteur_realiste — vérifiées identiques après
    correction du bug SHGC codé en dur).
    """
    setup()
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    fig.suptitle(
        f"Fig.V2E_R — Bilan Complet AVEC Réflecteur | Winnipeg {year} (CWEEDS)\n"
        f"Réflecteur : {refl_params['nom'][:45]} | Position optimale : "
        f"tilt={best['annuel']['tilt_deg']:.0f}° azim={best['annuel']['azim_deg']:+.0f}°",
        fontsize=10, fontweight="bold", y=1.01)
    plt.subplots_adjust(hspace=0.40, wspace=0.32)
    xm = np.arange(1, 13)

    # Flux mensuel
    ax = axes[0, 0]
    ax.set_facecolor(PAL["bg"])
    m = sim_avec.groupby("Month").agg(
        Qc=("Q_cond_W",     "mean"),
        Qs=("Q_sol_sans_W", "mean"),
        Qa=("Q_sol_avec_W", "mean"),
        Qcad=("Q_cadre_W",  "mean")).reindex(range(1, 13), fill_value=0)
    w = 0.20
    ax.bar(xm - w*1.5, m["Qc"].to_numpy(),   w, color=PAL["lblue"],  alpha=0.85, label="Pertes cond.")
    ax.bar(xm - w/2,   m["Qs"].to_numpy(),   w, color=PAL["teal"],   alpha=0.85, label="Gain SANS réfl.")
    ax.bar(xm + w/2,   m["Qa"].to_numpy(),   w, color=PAL["orange"], alpha=0.85, label="Gain AVEC réfl.")
    ax.bar(xm + w*1.5, m["Qcad"].to_numpy(), w, color=PAL["grey"],   alpha=0.75, label="Pont cadre")
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS, fontsize=8)
    ax.set_ylabel("W")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"Flux mensuels 2017")

    # Boost ratio mensuel
    ax = axes[0, 1]
    ax.set_facecolor(PAL["bg"])
    boost_m = (m["Qa"] / m["Qs"].replace(0, np.nan)).fillna(1.0).to_numpy()
    ax.bar(xm, boost_m,
           color=[PAL["green"] if b > 1.3 else PAL["gold"] for b in boost_m],
           alpha=0.85, edgecolor="white")
    ax.axhline(1.0, color=PAL["red"], ls="--", lw=2, label="Baseline")
    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax.set_ylabel("Boost ratio")
    ax.set_title(f"Boost ratio mensuel 2017")
    ax.legend(fontsize=8)

    # ΔT_surf_int mensuelle
    ax = axes[0, 2]
    ax.set_facecolor(PAL["bg"])
    dT_m = [sim_avec[sim_avec["Month"] == mo]["DeltaT_surf_int_C"].mean()
            for mo in range(1, 13)]
    ax.bar(xm, dT_m,
           color=[PAL["orange"] if d > 0 else PAL["grey"] for d in dT_m],
           alpha=0.85, edgecolor="white")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax.set_ylabel("ΔT_surf_int moy [°C]")
    ax.set_title(f"ΔT surface int. 2017")

    # Bilan annuel
    ax = axes[1, 0]
    ax.set_facecolor(PAL["bg"])
    Qc    = sim_avec["Q_cond_W"].sum()    / 1000
    Qs_s  = sim_avec["Q_sol_sans_W"].sum() / 1000
    Qs_a  = sim_avec["Q_sol_avec_W"].sum() / 1000
    Qpcm  = sim_avec["Q_pcm_avec_W"].sum() / 1000
    net_a = Qs_a - Qc
    vals  = [Qc, Qs_s, Qs_a, Qpcm, abs(net_a)]
    labs  = ["Pertes\ncond.", "Gain\nSANS", "Gain\nAVEC\n(fixe)", "Q_PCM", "Bilan\nnet"]
    cols_ = [PAL["lblue"], PAL["teal"], PAL["orange"], PAL["gold"],
             PAL["green"] if net_a > 0 else PAL["red"]]
    if gain_tracking_kWh is not None:
        # Gain AVEC réflecteur en mode suivi solaire = Gain SANS + contribution
        # tracking (même construction que Q_sol_avec_W, cohérence garantie)
        vals.append(Qs_s + gain_tracking_kWh)
        labs.append("Gain\nAVEC\n(tracking)")
        cols_.append(PAL["green"])
    bars  = ax.bar(labs, vals, color=cols_, alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.01,
                f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("kWh/an")
    ax.set_title(f"Bilan énergétique annuel {year}")

    # Heures actives
    ax = axes[1, 1]
    ax.set_facecolor(PAL["bg"])
    h_act = [int((sim_avec[sim_avec["Month"] == mo]["cos_i_reflecteur"] > COS_I_MIN_ACTIF).sum())
             for mo in range(1, 13)]
    ax.bar(xm, h_act, color=PAL["gold"], alpha=0.85, edgecolor="white")
    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS, fontsize=8, rotation=45)
    ax.set_ylabel("Heures actives/mois")
    ax.set_title(f"Heures actives réflecteur 2017")

    # Tableau KPI
    ax = axes[1, 2]
    ax.axis("off")
    Qb = (Qs_a - Qs_s)
    boost_g = (Qs_a - Qs_s) / max(Qs_s, 0.01) * 100
    boost_h = ((sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["Q_sol_avec_W"].sum()
              - sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["Q_sol_sans_W"].sum())
             / max(sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["Q_sol_sans_W"].sum(), 0.01) * 100)
    h_tot = int((sim_avec["cos_i_reflecteur"] > COS_I_MIN_ACTIF).sum())
    ER_d, ER_st = energy_rating(r_design["SHGC"], r_design["U_center"])
    txt = (
        f"━━ RÉFLECTEUR {refl_params['nom'][:20]} ━━━━━━━\n"
        f"  ρ={refl_params['rho']:.2f} | C={refl_params['C_geom']:.1f} | η={refl_params['eta_opt']:.2f}\n"
        f"  Position opt. annuelle : {year}\n"
        f"  tilt={best['annuel']['tilt_deg']:.0f}°  azim={best['annuel']['azim_deg']:+.0f}°\n"
        f"  (Sud=0°, Est<0°, Ouest>0°)\n\n"
        f"━━ BILAN {year} ━━━━━━━━━━━━━━━━━━━━\n"
        f"  Gain SANS réfl. : {Qs_s:.0f} kWh/an\n"
        f"  Gain AVEC réfl. : {Qs_a:.0f} kWh/an\n"
        f"  Gain réfl. seul : {Qb:.0f} kWh/an\n"
        f"  Boost annuel    : +{boost_g:.1f}%\n"
        f"  Boost hiver 2017: +{boost_h:.1f}%\n"
        f"  Q_PCM annuel    : {Qpcm:.0f} kWh/an\n"
        f"  Heures actives  : {h_tot} h/an\n\n"
        f"━━ FENÊTRE ━━━━━━━━━━━━━━━━━━━━━━\n"
        f"  R-value  : {r_design['R_win_imp']:.1f} ft²°Fh/BTU\n"
        f"  U-value  : {r_design['U_center']:.4f} W/m²·K\n"
        f"  ER Canada: {ER_d:.1f} kWh/m²/an"
    )
    ax.text(0.04, 0.98, txt, transform=ax.transAxes, fontsize=8.5, va="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#E8EAF6", alpha=0.85))
    ax.set_title(f"KPI V3 — {year}", fontsize=11, pad=8)
    _savefig_v3(fig, "figV2E_R.png")
