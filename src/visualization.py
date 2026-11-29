"""
visualization.py
All the figures of the paper and of the presentation. Each function draws one figure and saves it in figures/.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")                    # draw to files only, no window (works on any computer and on a server)
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from src.config import FIG, C, FUEL_COL, SCEN_COL, NOW, TARGET, PRICES


def setup_style():
    """Default look of every chart."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 11.5, "legend.fontsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"], "axes.titleweight": "bold",
        "axes.titlesize": 12.5, "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8,
        "xtick.color": C["ink2"], "ytick.color": C["ink2"], "legend.frameon": False,
    })
    FIG.mkdir(exist_ok=True)


def _save(fig, name):
    plt.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Part 1. Sector view
# ---------------------------------------------------------------------------
def plot_coal_by_country(by_country):
    top = by_country.head(12)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(top))[::-1]
    ax.barh(y, top["lignite"], color="#52514e", height=0.7, label="Lignite")
    ax.barh(y, top["hard coal"], left=top["lignite"], color=C["muted"], height=0.7, label="Hard coal",
            edgecolor="white", linewidth=1.5)
    ax.set_yticks(y, top.index)
    for yi, v in zip(y, top["total"]):
        ax.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=8, color=C["ink2"])
    ax.set(xlabel="Operating coal capacity (GW)", title="Europe's coal fleet is concentrated in Germany and Poland")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    _save(fig, "s1_coal_by_country")


def plot_coal_schedule(years_s, left_eu, left_de):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.fill_between(years_s, left_eu, color="#52514e", alpha=0.25, step="post")
    ax.step(years_s, left_eu, where="post", color="#52514e", lw=2, label="Europe (EU-27 + UK + NO + CH)")
    ax.step(years_s, left_de, where="post", color=C["blue"], lw=2, label="of which Germany")
    ax.axvline(2030, color=C["ink2"], ls=":", lw=1)
    ax.text(2030.15, max(left_eu) * 0.92, "2030", color=C["ink2"], fontsize=8)
    ax.set(xlabel="Year", ylabel="Coal still operating (GW)", ylim=(0, None),
           title="Coal left each year according to GEM retirement dates")
    ax.legend()
    _save(fig, "s1_coal_schedule")


def plot_stranded_assets(plants):
    top10 = plants.head(10)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    yy = np.arange(len(top10))[::-1]
    ax.barh(yy, top10["bnEUR_100"], color=[C["blue"] if r else C["muted"] for r in top10.is_RWE], height=0.7)
    iso = {"Poland": "PL", "Germany": "DE", "Czech Republic": "CZ", "Bulgaria": "BG", "Romania": "RO", "Netherlands": "NL"}
    labels = []
    for n, c in zip(top10["Plant / Project name"], top10["Country/area"]):
        labels.append(f"{n.replace(' power station', '').replace(' Power Station', '')} ({iso.get(c, c[:2].upper())})")
    ax.set_yticks(yy, labels, fontsize=8)
    for yi, v in zip(yy, top10["bnEUR_100"]):
        ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=7.5, color=C["ink2"])
    ax.set(xlabel="Carbon cost at €100/t (bn € per year)", title="Top 10 most exposed coal plants (blue = RWE)")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    ax.scatter(plants["lon"], plants["lat"], s=plants["MtCO2"] * 6, alpha=0.55,
               c=np.where(plants.is_RWE, C["blue"], C["muted"]), edgecolor="white", linewidth=0.6)
    country_labels = {"Germany": (10.0, 51.2), "Poland": (19.0, 52.3), "Czechia": (15.3, 49.6), "Bulgaria": (25.2, 42.6),
                      "Netherlands": (5.3, 52.6), "Spain": (-3.7, 40.2), "Italy": (12.5, 42.5), "Romania": (24.8, 45.9)}
    for nm, (lo, la) in country_labels.items():
        ax.text(lo, la + 1.1, nm, fontsize=7, color=C["ink2"], ha="center")
    ax.set(xlim=(-10, 30), ylim=(36, 60), xlabel="Longitude", ylabel="Latitude", title="Where the CO₂ is (bubble = MtCO₂/yr)")
    _save(fig, "s1_stranded_assets")


def _gap_colours(countries, gaps):
    cols = []
    for c, gp in zip(countries, gaps):
        if c == "Germany":
            cols.append(C["blue"])
        elif gp < 0:
            cols.append(C["orange"])
        else:
            cols.append(C["aqua"])
    return cols


def plot_country_gap(ctry):
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    yy = np.arange(len(ctry))
    ax.barh(yy, ctry.gap_TWh, color=_gap_colours(ctry.country, ctry.gap_TWh), height=0.7)
    ax.axvline(0, color=C["ink"], lw=1)
    ax.set_yticks(yy, ctry.country, fontsize=10)
    for yi, gp in enumerate(ctry.gap_TWh):
        ax.text(gp + (2 if gp >= 0 else -2), yi, f"{gp:+.0f}", va="center", ha="left" if gp >= 0 else "right",
                fontsize=9, color=C["ink2"])
    ax.set(xlabel="Expected new wind + solar output by 2030 minus coal output (TWh/yr)",
           title="Country view: the coal countries have the smallest pipelines")
    ax.set_xlim(ctry.gap_TWh.min() * 1.25, max(ctry.gap_TWh.max() * 1.3, 20))
    ax.grid(axis="y", visible=False)
    _save(fig, "s1_country_gap")


def plot_peers(peers):
    pc = peers[peers.coal_GW >= 0.5].sort_values("gap_TWh").copy()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    yy = np.arange(len(pc))
    ax.barh(yy, -pc.coal_TWh, color="#52514e", height=0.7, label="Coal output to replace (TWh/yr)")
    ax.barh(yy, pc.exp_new_RE_TWh, color=C["blue"], height=0.7, label="Expected new wind + solar by 2030 (TWh/yr)")
    ax.axvline(0, color=C["ink"], lw=1)
    ax.set_yticks(yy, [f"{c}{'  ◀' if c == 'RWE' else ''}" for c in pc.company], fontsize=12)
    xmax = max(pc.exp_new_RE_TWh.max(), pc.coal_TWh.max()) * 1.15
    ax.set_xlim(-xmax, xmax)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))   # coal bars are negative
    ax.set(xlabel="TWh per year (coal to the left, new wind + solar to the right)",
           title="European utilities: coal to replace vs expected new wind + solar (European assets)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    _save(fig, "s1_peers")


# ---------------------------------------------------------------------------
# Part 2. RWE
# ---------------------------------------------------------------------------
def plot_portfolio_coal_timeline(mix, coal):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    order = ["coal", "gas", "wind", "solar", "other"]
    ax.bar(order, mix[order], color=[FUEL_COL[f] for f in order], width=0.65)
    for i, v in enumerate(mix[order]):
        ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8, color=C["ink2"])
    ax.set(ylabel="GW (equity share)", title="RWE operating capacity in GEM")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ct = coal.sort_values(["close_contract", "coal_mw"], ascending=[True, False]).reset_index(drop=True)
    for i, r in ct.iterrows():
        start = max(r["Start year"], 2015)
        ax.barh(i, r.close_contract - start, left=start, height=0.62, color="#52514e" if r.kind == "lignite" else C["muted"])
        if r.close_reserve > r.close_contract:
            ax.barh(i, r.close_reserve - r.close_contract, left=r.close_contract, height=0.62,
                    color="none", edgecolor=C["red"], hatch="////", linewidth=0)
        ax.text(2015.2, i, f"{r.label}  ({r.coal_mw:.0f} MW)", va="center", fontsize=7, color="white")
    ax.axvline(2030.25, color=C["red"], lw=1.5)
    ax.text(2030.4, -0.9, "31 Mar 2030\nlignite exit", fontsize=7.5, color=C["red"], va="top")
    ax.set_xticks(range(2015, 2035, 3))
    ax.set(xlim=(2015, 2034), ylim=(len(ct) - 0.5, -1.2), yticks=[], xlabel="Year",
           title="RWE coal units until closure (hatched = possible reserve until 2033)")
    ax.grid(axis="y", visible=False)
    _save(fig, "r1_portfolio_coal_timeline")


def plot_history(hist):
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.bar(hist.year, hist.additions_adj_GW, width=0.7, color=C["blue"])
    best3 = hist.additions_adj_GW.rolling(3).mean()
    i_best = int(best3.idxmax())
    ax.plot(hist.year[i_best - 2:i_best + 1], [best3.max()] * 3, color=C["ink"], lw=2)
    ax.text(hist.year[i_best] + 0.45, best3.max(), f"best 3-year\naverage {best3.max():.2f}", va="center", fontsize=10, color=C["ink"])
    ax.text(0.01, 0.97, "Coverage-adjusted basis (GEM-visible ÷ 0.64), the decisive basis for C2.\n"
            "GEM-visible = bars × 0.64. RWE reports 2.0 GW (2024) and 2.8 GW (2025)\ncommissioned, all technologies incl. batteries.",
            transform=ax.transAxes, va="top", fontsize=9.5, color=C["ink2"])
    ax.set(xlabel="Year", ylabel="GW per year (equity share)", ylim=(0, hist.additions_adj_GW.max() * 1.45),
           title="RWE wind + solar commissioned per year (coverage-adjusted)")
    ax.grid(axis="x", visible=False)
    _save(fig, "r2_history")


def plot_pipeline_composition(comp):
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    left = np.zeros(len(comp))
    for t in comp.columns:
        ax.barh(comp.index[::-1], comp[t][::-1], left=left[::-1], color=FUEL_COL[t], height=0.6, label=t,
                edgecolor="white", linewidth=1.5)
        left = left + comp[t].to_numpy()
    for yi, v in enumerate(comp.sum(axis=1)[::-1]):
        ax.text(v + 0.05, yi, f"{v:.1f} GW", va="center", fontsize=9, color=C["ink2"])
    ax.set(xlabel="Expected new wind + solar online by 2030 (GW, RWE equity, main case)", title="Where RWE's expected new capacity is")
    ax.legend(fontsize=9)
    ax.grid(axis="y", visible=False)
    _save(fig, "r5_pipeline_composition")


def plot_scenarios(newgw_draws, ratio_draws, need_new_gw, r05):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    fut = np.arange(NOW, TARGET + 1)
    w = (fut - NOW) / (TARGET - NOW)
    for name in ["Track record", "Current plan", "Full delivery"]:
        q05, q25, q50, q75, q95 = np.percentile(newgw_draws[(name, "GEM")], [5, 25, 50, 75, 95])
        col = SCEN_COL[name]
        ax.fill_between(fut, q05 * w, q95 * w, color=col, alpha=0.12, lw=0)
        ax.fill_between(fut, q25 * w, q75 * w, color=col, alpha=0.28, lw=0)
        ax.plot(fut, q50 * w, color=col, lw=2, label=f"{name}: {q50:.1f} GW by 2030")
    ax.axhline(need_new_gw, color=C["red"], ls="--", lw=1.3)
    ax.text(NOW + 0.05, need_new_gw + 0.3, f"{need_new_gw:.1f} GW needed for ratio = 1", fontsize=10.5, color=C["red"], ha="left", va="bottom")
    ax.set(xlabel="Year", ylabel="New wind + solar since end 2025 (GW, RWE equity)", xlim=(NOW, TARGET + 0.1),
           title="New capacity by 2030, GEM-visible basis\n(straight line from 2025 to the 2030 median and bands)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9.5, ncol=1)
    ax = axes[1]
    bins = np.linspace(0, 2.5, 51)
    for name in ["Track record", "Current plan", "Full delivery"]:
        r_ = ratio_draws[(name, "GEM")]
        ax.hist(r_, bins=bins, color=SCEN_COL[name], alpha=0.45, label=f"{name}: P(≥1) ≈ {r05((r_ >= 1).mean()):.2f}")
    ax.axvline(1, color=C["ink"], ls="--", lw=1.2)
    ax.set(xlabel="Replacement ratio in 2030 (GEM-visible basis)", ylabel="Monte Carlo draws", title="Is RWE's coal output replaced?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9.5, ncol=1)
    _save(fig, "r3_scenarios")


def plot_tornado(sens):
    s = sens.drop(index="Base case").dropna(subset=["ratio_median"])
    base_med = sens.loc["Base case", "ratio_median"]
    s = s.assign(delta=s.ratio_median - base_med).sort_values("delta")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    yy = np.arange(len(s))
    ax.barh(yy, s.delta, left=base_med, color=[C["aqua"] if d > 0 else C["orange"] for d in s.delta], height=0.65)
    ax.axvline(base_med, color=C["ink"], lw=1)
    ax.axvline(1, color=C["red"], ls="--", lw=1)
    ax.set_yticks(yy, s.index, fontsize=11)
    for yi, m in enumerate(s.ratio_median):
        ax.text(max(m, base_med) + 0.02, yi, f"{m:.2f}", va="center", fontsize=11, color=C["ink2"])
    ax.set(xlabel="Median replacement ratio", title=f"Sensitivity of the ratio (base {base_med:.2f}; red line = 1)")
    ax.grid(axis="y", visible=False)
    _save(fig, "r4_tornado")


# ---------------------------------------------------------------------------
# Part 3. Extensions
# ---------------------------------------------------------------------------
def plot_emissions_intensity(reported, calib, em_paths, anchor, gap, int_target, int_2022):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.plot(reported.index, reported.values, color=C["ink"], marker="o", lw=2, label="RWE Scope 1, reported")
    ax.plot(calib.index, calib.fitted_Mt, color=C["muted"], ls="--", lw=1.2, label="Our model × B")
    for lab, ls in [("contract 2030", "-"), ("reserve to 2033 (dispatched at 10%)", ":")]:
        d = em_paths[(em_paths.scenario == "Current plan") & (em_paths.case == lab)]
        ax.plot(np.r_[NOW, d.year], np.r_[reported[2025], d.Mt * anchor], color=C["blue"], ls=ls, lw=2,
                label=f"Projection, {lab.replace(' (dispatched at 10%)', '')}")
    ax.set(xlabel="Year", ylabel="Scope 1, MtCO₂e per year", ylim=(0, None), title="RWE Scope 1 emissions (MtCO₂e)")
    ax.legend(fontsize=9, loc="lower left")
    ax = axes[1]
    gg = gap[gap["coal case"] == "contract 2030"].set_index("scenario")
    xx = np.arange(len(gg))
    ax.bar(xx, gg.intensity_t_MWh, color=[SCEN_COL[s_] for s_ in gg.index], width=0.55)
    ax.errorbar(xx, gg.intensity_t_MWh, yerr=[gg.intensity_t_MWh - gg.intensity_p05, gg.intensity_p95 - gg.intensity_t_MWh],
                fmt="none", ecolor=C["ink2"], capsize=4, lw=1)
    ax.axhline(int_target, color=C["red"], ls="--", lw=1.4, label=f"SBTi target 2030: {int_target:.3f}")
    ax.set_ylim(0, 0.31)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_xticks(xx, gg.index)
    ax.set_xlim(-0.5, 2.5)
    ax.set(ylabel="tCO₂e per MWh generated, 2030", title=f"2030 intensity, coal closed by contract (2022: {int_2022:.2f})")
    ax.grid(axis="x", visible=False)
    _save(fig, "g1_emissions_intensity")


def plot_carbon_cost_ratio(var_tab):
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    xx = np.arange(len(PRICES))
    wd = 0.26
    for i, (col, lab, colr) in enumerate(zip(var_tab.columns, ["2025, reported", "2030, coal closed", "2030, 3 GW in reserve"],
                                             [C["muted"], C["blue"], C["orange"]])):
        vals = var_tab[col].to_numpy() * 100
        ax.bar(xx + (i - 1) * wd, vals, width=wd - 0.02, color=colr, label=lab)
        for xv, v in zip(xx + (i - 1) * wd, vals):
            ax.text(xv, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=C["ink2"])
    ax.set_xticks(xx, [f"€{p}/t" for p in PRICES])
    ax.set(ylabel="Carbon cost / EBITDA (%)", title="Gross carbon cost relative to EBITDA (before pass-through)")
    ax.legend(fontsize=9)
    ax.grid(axis="x", visible=False)
    _save(fig, "g2_carbon_cost_ratio")


def plot_carbon_bill(bill):
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    d = bill[bill["coal case"] == "contract 2030"]
    for p, col in zip(PRICES, [C["muted"], C["blue"], C["violet"], C["red"]]):
        ax.plot(d.year, d[f"bn€ at €{p}/t"], marker="o", color=col, lw=1.8, label=f"€{p}/t")
    ax.plot(d.year, d["bn€ rising path"], marker="s", color=C["ink"], ls="--", lw=1.8, label="rising €82 → €150/t")
    ax.set_xticks(d.year)
    ax.set(xlabel="Year", ylabel="Gross carbon cost (bn € per year)", ylim=(0, None),
           title="RWE's yearly carbon bill as the coal plants close (Current plan, law)")
    ax.legend(fontsize=9, ncol=2)
    _save(fig, "g3_carbon_bill")


def plot_levers(levers, int_target):
    fig, ax = plt.subplots(figsize=(9, 4.0))
    lv = levers.iloc[::-1]
    yy = np.arange(len(lv))
    colors = [C["orange"] if "reserve" in i else (C["muted"] if i.startswith("Base") else C["aqua"]) for i in lv.index]
    ax.barh(yy, lv["intensity (t/MWh)"], color=colors, height=0.6)
    ax.axvline(int_target, color=C["red"], ls="--", lw=1.4)
    ax.text(int_target - 0.002, -0.75, f"SBTi target {int_target:.3f}", color=C["red"], fontsize=9, ha="right")
    short = {"Base": "Base (identifiable projects)", "L1": "L1: + 6.3 GW wind and solar", "L2": "L2: gas as backup (CF 0.30)",
             "L3 (avoided risk)": "L3 risk: lignite reserve to 2033", "L1 + L2 together": "L1 + L2 together"}
    ax.set_yticks(yy, [short[i.split(":")[0]] for i in lv.index])
    for yi, v in enumerate(lv["intensity (t/MWh)"]):
        ax.text(max(v, int_target) + 0.003, yi, f"{v:.3f}", va="center", fontsize=9, color=C["ink2"])
    ax.set_ylim(-1.1, len(lv) - 0.5)
    ax.set(xlabel="2030 emission intensity (tCO₂e/MWh, median)", xlim=(0, 0.26),
           title="Decarbonization levers: effect on RWE's 2030 intensity")
    ax.grid(axis="y", visible=False)
    _save(fig, "g4_levers")


# ---------------------------------------------------------------------------
# Figures for the oral presentation (one message each, large text)
# ---------------------------------------------------------------------------
def plot_slides(ratio_draws, ctry, gap, int_target):
    slides = FIG / "slides"
    slides.mkdir(exist_ok=True)
    with plt.rc_context({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 20, "xtick.labelsize": 18,
                         "ytick.labelsize": 18, "legend.fontsize": 18}):
        fig, ax = plt.subplots(figsize=(12, 6.2))
        bins = np.linspace(0, 1.8, 61)
        for name in ["Current plan", "Full delivery"]:
            r_ = ratio_draws[(name, "GEM")]
            ax.hist(r_, bins=bins, color=SCEN_COL[name], alpha=0.55, label=f"{name}: median {np.median(r_):.2f}")
        ax.axvline(1, color=C["ink"], ls="--", lw=2.5)
        ax.text(1.03, ax.get_ylim()[1] * 0.95, "coal output\nfully replaced", fontsize=18, color=C["ink"], va="top")
        ax.set(xlabel="Replacement ratio in 2030 (GEM-visible basis)", ylabel="Monte Carlo draws", yticks=[])
        ax.legend(loc="upper left", frameon=False)
        ax.grid(False)
        for sp_ in ["top", "right", "left"]:
            ax.spines[sp_].set_visible(False)
        fig.savefig(slides / "slide_ratio_hist.png", bbox_inches="tight", dpi=150)
        plt.close(fig)

        top = ctry.sort_values("coal_GW", ascending=False).head(8).sort_values("gap_TWh")
        fig, ax = plt.subplots(figsize=(12, 6.2))
        ax.barh(np.arange(len(top)), top.gap_TWh, color=_gap_colours(top.country, top.gap_TWh), height=0.65)
        ax.axvline(0, color=C["ink"], lw=1.5)
        ax.set_yticks(np.arange(len(top)), top.country)
        for yi, gp in enumerate(top.gap_TWh):
            ax.text(gp + (2 if gp >= 0 else -2), yi, "0" if abs(gp) < 0.5 else f"{gp:+.0f}", va="center",
                    ha="left" if gp >= 0 else "right", fontsize=18)
        ax.set(xlabel="New wind + solar output by 2030 minus coal output (TWh/yr)")
        ax.set_xlim(top.gap_TWh.min() * 1.3, max(top.gap_TWh.max() * 1.5, 25))
        ax.grid(False)
        for sp_ in ["top", "right"]:
            ax.spines[sp_].set_visible(False)
        fig.savefig(slides / "slide_country_gap.png", bbox_inches="tight", dpi=150)
        plt.close(fig)

        gg = gap[gap["coal case"] == "contract 2030"].set_index("scenario")
        fig, ax = plt.subplots(figsize=(10, 6.2))
        xx = np.arange(len(gg))
        ax.bar(xx, gg.intensity_t_MWh, color=[SCEN_COL[s_] for s_ in gg.index], width=0.55)
        for xi, v in zip(xx, gg.intensity_t_MWh):
            ax.text(xi, v + 0.006, f"{v:.2f}", ha="center", fontsize=20, fontweight="bold")
        ax.axhline(int_target, color=C["red"], ls="--", lw=2.5)
        ax.annotate(f"SBTi\ntarget\n{int_target:.2f}", xy=(1.01, int_target), xycoords=("axes fraction", "data"),
                    ha="left", va="center", color=C["red"], fontsize=18, annotation_clip=False)
        ax.set_xticks(xx, gg.index)
        ax.set(ylabel="tCO₂e per MWh, 2030", ylim=(0, 0.27))
        ax.grid(False)
        for sp_ in ["top", "right"]:
            ax.spines[sp_].set_visible(False)
        fig.savefig(slides / "slide_intensity.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
