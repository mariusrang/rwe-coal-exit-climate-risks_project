"""
model.py
Every calculation of the project: carbon exposure of Europe's coal fleet, the country and peer views,
the calibration on RWE's reported emissions, the replacement ratio, the Monte Carlo scenarios, the
criteria C1 and C2, the benchmarks, the sensitivities, and the extensions (SBTi intensity, emission gap,
carbon costs, firm capacity and decarbonization levers).
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (SEED, N, TARGET, NOW, H_YEAR, CF_RANGE, CF_MODE, EF, RE, PIPE_STATUS, EU27, EUROPE, PEERS,
                        ON_TIME, P_CON, RHO, PRICES, MARGINS, RISING_START, RISING_END, EEMS_COAL_SHARE,
                        REPORTED_SCOPE1, GEN_2022_FOSSIL, RE_OUTPUT_2022, OTHER_RE_TWH, RWE_REPORTED_COMMISSIONED,
                        RWE_GUIDANCE_GW_2026_31, P_PRE_OLD, P_ANN_OLD, INT_2022, INT_PUBLISHED, SBTI_CUT,
                        EBITDA_2025, EBITDA_2027, RESERVE_CF, GLOBAL_2022, IEA_2030, NECP_MULT, CREDIT, FOSSIL)
from src.data_processing import company_units, expected_pipeline_twh, build_rates


# ===========================================================================
# Part 1. Sector view
# ===========================================================================
def coal_by_country(coal_eu):
    """Operating coal capacity per country, split into lignite and hard coal (GW)."""
    by_country = coal_eu.pivot_table(index="Country/area", columns="coal_kind", values="Capacity (MW)",
                                     aggfunc="sum", fill_value=0) / 1000
    by_country["total"] = by_country.sum(axis=1)
    by_country = by_country.sort_values("total", ascending=False)
    share = by_country.loc[["Germany", "Poland"], "total"].sum() / by_country.total.sum()
    print(f"Operating coal in Europe: {by_country.total.sum():.1f} GW ({share:.0%} in Germany and Poland)")
    return by_country


def retirement_schedule(coal_eu):
    """Coal still running each year 2025-2040 if every unit closes in its GEM retirement year."""
    years_s = np.arange(2025, 2041)
    de = coal_eu[coal_eu["Country/area"] == "Germany"]
    left_eu = []
    left_de = []
    for y in years_s:
        left_eu.append(coal_eu.loc[~(coal_eu["Retired year"] <= y), "Capacity (MW)"].sum() / 1000)
        left_de.append(de.loc[~(de["Retired year"] <= y), "Capacity (MW)"].sum() / 1000)
    print(f"coal left in 2030 if all dated units close: {left_eu[5]:.1f} of {left_eu[0]:.1f} GW")
    return years_s, left_eu, left_de


def carbon_exposure(coal_eu):
    """Carbon cost of each European coal plant at several carbon prices (Question 1 of the project resources)."""
    coal_eu = coal_eu.copy()
    coal_eu["ef"] = coal_eu["coal_kind"].map(EF)
    coal_eu["twh"] = coal_eu["Capacity (MW)"] / 1000 * CF_MODE["coal"] * H_YEAR
    coal_eu["mt"] = coal_eu["twh"] * coal_eu["ef"]          # MtCO2 per year
    for p in PRICES:
        coal_eu[f"cost_{p}"] = coal_eu["mt"] * p / 1000      # bn EUR per year
    # one row per plant; the ** unpacks a dictionary of extra columns
    plants = (coal_eu.groupby(["Plant / Project name", "Country/area"])
              .agg(GW=("Capacity (MW)", lambda s: s.sum() / 1000), MtCO2=("mt", "sum"),
                   kind=("coal_kind", "first"), owner=("Owner(s)", "first"),
                   lat=("Latitude", "mean"), lon=("Longitude", "mean"),
                   **{f"bnEUR_{p}": (f"cost_{p}", "sum") for p in PRICES})
              .reset_index().sort_values("MtCO2", ascending=False))
    plants["EUR_per_MWh_at_100"] = 100 * plants["MtCO2"] / (plants["GW"] * CF_MODE["coal"] * H_YEAR)
    plants["is_RWE"] = plants["owner"].fillna("").str.contains(r"\bRWE\b")
    total_cost = {p: round(coal_eu[f"cost_{p}"].sum(), 1) for p in PRICES}
    print("yearly carbon bill of Europe's operating coal fleet (bn EUR):", total_cost)
    return plants


def break_even_prices(coal_eu):
    """Carbon cost per MWh and break-even carbon price (= margin / emission factor) for each type of coal."""
    rows = []
    for kind in ["lignite", "hard coal"]:
        row = {"coal type": kind, "GW in Europe": coal_eu.loc[coal_eu.coal_kind == kind, "Capacity (MW)"].sum() / 1000}
        for p in PRICES:
            row[f"carbon cost at €{p}/t (€/MWh)"] = EF[kind] * p
        for m in MARGINS:
            row[f"break-even price, margin €{m} (€/t)"] = m / EF[kind]
        rows.append(row)
    return pd.DataFrame(rows).set_index("coal type")


def country_gap(eu, coal_eu, build_rate):
    """Expected new wind + solar output by 2030 minus coal output, for countries with at least 0.5 GW of coal."""
    rows = []
    for c, g in eu.groupby("Country/area"):
        coal_gw = coal_eu.loc[coal_eu["Country/area"] == c, "Capacity (MW)"].sum() / 1000
        if coal_gw < 0.5:
            continue
        dated_pipe = g.Type.isin(RE) & g.Status.isin(PIPE_STATUS) & (g["Start year"] <= TARGET)
        rows.append({"country": c, "coal_GW": coal_gw, "coal_TWh": coal_gw * CF_MODE["coal"] * H_YEAR,
                     "pipeline_GW_dated": g.loc[dated_pipe, "Capacity (MW)"].sum() / 1000,
                     "exp_new_RE_TWh": expected_pipeline_twh(g, build_rate)})
    ctry = pd.DataFrame(rows)
    ctry["gap_TWh"] = ctry.exp_new_RE_TWh - ctry.coal_TWh
    ctry["ratio"] = ctry.exp_new_RE_TWh / ctry.coal_TWh
    ctry = ctry.sort_values("gap_TWh")
    eu_ratio = ctry.exp_new_RE_TWh.sum() / ctry.coal_TWh.sum()
    print(f"countries with >= 0.5 GW coal: ratio of expected new wind+solar to coal output {eu_ratio:.2f}")
    return ctry, eu_ratio


def peer_table(gipt, eu, build_rate):
    """Coal to replace and expected new wind + solar for large European utilities (European assets only)."""
    rows = []
    for name, rx in PEERS.items():
        u = company_units(rx, eu)
        op_ = u[(u.Status == "operating") & ~(u["Retired year"] <= 2025)]
        coal_gw = op_.loc[op_.Type == "coal", "mw_eq"].sum() / 1000
        rows.append({
            "company": name, "units_in_Europe": len(u), "parent_coverage": u["Parent(s)"].notna().mean(),
            "coal_GW": coal_gw, "gas_GW": op_.loc[op_.Type == "oil/gas", "mw_eq"].sum() / 1000,
            "wind_solar_GW": op_.loc[op_.Type.isin(RE), "mw_eq"].sum() / 1000,
            "exp_new_RE_TWh": expected_pipeline_twh(u, build_rate), "coal_TWh": coal_gw * CF_MODE["coal"] * H_YEAR})
    peers = pd.DataFrame(rows)
    # Same correction for RWE as in Part 2: Eemshaven (75% coal) belongs to RWE although GEM lists it under E.ON
    eems_mask = gipt["Plant / Project name"].eq("Eemshaven power station") & gipt.Type.eq("coal")
    peers.loc[peers.company == "RWE", "coal_GW"] += gipt.loc[eems_mask, "Capacity (MW)"].sum() / 1000 * 0.75
    peers["coal_TWh"] = peers.coal_GW * CF_MODE["coal"] * H_YEAR
    peers["gap_TWh"] = peers.exp_new_RE_TWh - peers.coal_TWh
    peers["ratio"] = np.where(peers.coal_TWh > 2, peers.exp_new_RE_TWh / peers.coal_TWh.where(peers.coal_TWh > 2), np.nan)
    return peers.sort_values("coal_GW", ascending=False)


# ===========================================================================
# Part 2. RWE: calibration and coal to replace
# ===========================================================================
def calibrate(rwe):
    """Fit reported Scope 1 = B x modelled emissions (regression through the origin) and validate it."""
    reported = pd.Series(REPORTED_SCOPE1, name="reported_Mt")
    fossil_all = rwe[rwe.Type.isin(FOSSIL) & rwe.Status.isin(["operating", "retired", "mothballed"]) & rwe["Start year"].notna()].copy()
    is_gas = fossil_all.Type.eq("oil/gas")
    fossil_all["ef"] = np.where(is_gas, EF["gas"], fossil_all.coal_kind.map(EF))
    fossil_all["cf"] = np.where(is_gas, CF_MODE["gas"], CF_MODE["coal"])
    fossil_all["share_fossil"] = np.where(fossil_all.corrected, EEMS_COAL_SHARE, 1.0)

    def modelled(year):
        """Modelled emissions (Mt) and output (TWh) of RWE's fossil fleet in a given year."""
        running = fossil_all[(fossil_all["Start year"] <= year) & ~(fossil_all["Retired year"] < year)]
        gw = running.mw_eq / 1000 * running.share_fossil
        return float((gw * running.cf * running.ef).sum() * H_YEAR), float((gw * running.cf).sum() * H_YEAR)

    calib = pd.DataFrame({"modelled_Mt": [modelled(y)[0] for y in reported.index],
                          "modelled_TWh": [modelled(y)[1] for y in reported.index]}, index=reported.index).join(reported)
    x_ = calib.modelled_Mt.to_numpy()
    y_ = calib.reported_Mt.to_numpy()
    B = float((x_ * y_).sum() / (x_ * x_).sum())           # least squares slope of a line through the origin
    calib["fitted_Mt"] = B * calib.modelled_Mt
    calib["residual_Mt"] = calib.reported_Mt - calib.fitted_Mt
    calib.index.name = "year"
    B_SE = float(np.sqrt((calib.residual_Mt ** 2).sum() / (len(calib) - 1) / (x_ ** 2).sum()))
    B_R2 = 1 - (calib.residual_Mt ** 2).sum() / ((y_ - y_.mean()) ** 2).sum()
    t90 = stats.t.ppf(0.95, len(calib) - 1)
    B_DRAW = np.clip(np.random.default_rng(SEED + 7).normal(B, B_SE, N), 0.3, 1.5)   # 5,000 values of B for the Monte Carlo
    print(f"reported = {B:.2f} x modelled, se(B) = {B_SE:.3f}, 90% CI [{B - t90 * B_SE:.2f}, {B + t90 * B_SE:.2f}], R² = {B_R2:.2f}")

    # Leave-one-out validation
    def fit_b(idx):
        xx = calib.loc[idx, "modelled_Mt"].to_numpy()
        yy = calib.loc[idx, "reported_Mt"].to_numpy()
        return float((xx * yy).sum() / (xx * xx).sum())

    oos = []
    for yr in calib.index:
        b_ = fit_b([i for i in calib.index if i != yr])
        pred = b_ * calib.loc[yr, "modelled_Mt"]
        oos.append({"held-out year": yr, "B without it": b_, "predicted Mt": pred, "reported Mt": calib.loc[yr, "reported_Mt"],
                    "error %": 100 * (pred / calib.loc[yr, "reported_Mt"] - 1)})
    oos = pd.DataFrame(oos).set_index("held-out year")
    B_TRAIN = fit_b([2019, 2021, 2022, 2023])
    B_GEN = GEN_2022_FOSSIL / calib.loc[2022, "modelled_TWh"]     # output calibration on 2022 generation
    print(f"out of sample: fit on 2019-2023 predicts 2025 at {oos.loc[2025, 'error %']:+.0f}%; B_gen = {B_GEN:.2f}")
    return {"calib": calib, "B": B, "B_SE": B_SE, "B_DRAW": B_DRAW, "oos": oos, "B_TRAIN": B_TRAIN, "B_GEN": B_GEN,
            "modelled": modelled, "reported": reported}


def coal_to_replace(coal, coal_cf_eff):
    """GW of coal to close (main case and two variants) and the coal output to replace (TWh/yr)."""
    coal_gw_main = coal.coal_mw.sum() / 1000
    coal_gw_noeems = coal.loc[~coal.corrected, "coal_mw"].sum() / 1000
    coal_gw_nogkm = coal_gw_main - coal.loc[coal.plant.str.contains("GKM"), "coal_mw"].sum() / 1000
    coal_twh = coal_gw_main * coal_cf_eff * H_YEAR
    print(f"coal to close: {coal_gw_main:.2f} GW -> {coal_twh:.1f} TWh/yr at CF {coal_cf_eff:.2f}")
    return coal_gw_main, coal_gw_noeems, coal_gw_nogkm, coal_twh


# ===========================================================================
# Part 2. The replacement ratio in expected value, and the bridge from Lab 5
# ===========================================================================
def expected_twh(pipe, adj, mask=None, basis="GEM", p_col="p_main"):
    """Expected yearly output (TWh) of the pipeline, or of the projects selected by mask."""
    if mask is None:
        d = pipe
    else:
        d = pipe[mask]
    if basis == "adjusted":
        a = adj[d.index]
    else:
        a = 1.0
    return float((d[p_col] * d.gw * a * d.grp.map(CF_MODE)).sum() * H_YEAR)


def metric_table(pipe, adj, coal_twh):
    """Replacement ratio in expected value: portfolio vs Germany + Netherlands, GEM-visible vs coverage-adjusted."""
    return pd.DataFrame({
        "GEM-visible": {"Portfolio (worldwide pipeline)": expected_twh(pipe, adj) / coal_twh,
                        "Germany + Netherlands only": expected_twh(pipe, adj, pipe.de_nl) / coal_twh},
        "coverage-adjusted": {"Portfolio (worldwide pipeline)": expected_twh(pipe, adj, basis="adjusted") / coal_twh,
                              "Germany + Netherlands only": expected_twh(pipe, adj, pipe.de_nl, basis="adjusted") / coal_twh},
    })


def bridge_table(rwe, pipe, adj, build_rate, coal_gw_main, coal_gw_noeems, coal_cf_eff, coal_twh):
    """How each correction moves the expected ratio from the Lab 5 logic to the current main case."""
    raw = rwe[rwe.Type.isin(RE) & rwe.Status.isin(PIPE_STATUS) & ~(rwe["Start year"] > TARGET)].copy()
    raw["gw"] = raw.mw_eq / 1000
    raw_cf = raw.grp.map(CF_MODE)
    is_off_raw = raw.grp.eq("offshore")
    undated_raw = raw["Start year"].isna() & ~raw.Status.eq("construction")

    def raw_twh(p, mask=None):
        if mask is None:
            m = np.ones(len(raw), bool)
        else:
            m = mask.to_numpy()
        return float((p * raw.gw * raw_cf)[m].sum() * H_YEAR)

    def bridge_ratio(eems=False, calib_cf=False, sector_rest=False, sector_off=False, dated=False, evidence=False):
        base_sec = raw.grp.map(build_rate) * ON_TIME
        pre = np.where(is_off_raw, base_sec if sector_off else P_PRE_OLD, base_sec if sector_rest else P_PRE_OLD)
        ann = np.where(is_off_raw, 0.0, 0.5 * base_sec if sector_rest else P_ANN_OLD)
        p = np.select([raw.Status.eq("construction"), raw.Status.eq("pre-construction"), raw.Status.eq("announced")],
                      [P_CON, pre, ann], 0.0)
        if dated:
            p = np.where(undated_raw, 0.0, p)
        if evidence:
            twh = raw_twh(p, ~is_off_raw) + expected_twh(pipe, adj, pipe.grp.eq("offshore"))
        else:
            twh = raw_twh(p)
        coal_gw_ = coal_gw_main if eems else coal_gw_noeems
        cf_ = coal_cf_eff if calib_cf else CF_MODE["coal"]
        return twh / (coal_gw_ * cf_ * H_YEAR)

    steps = [("Eemshaven added to RWE's coal (GEM lists it under E.ON)", "eems"),
             ("coal capacity factor calibrated on reported emissions (0.50 -> 0.50 x B)", "calib_cf"),
             ("onshore/solar: GEM-wide sector build rates instead of RWE-specific rates", "sector_rest"),
             ("undated projects excluded (only identifiable projects count)", "dated"),
             ("offshore: project-level public evidence instead of the RWE-specific rate", "evidence")]
    start = bridge_ratio()
    rows = [("Lab 5 logic, no Eemshaven (Lab 5 Monte Carlo median: 1.10)", start, np.nan, np.nan)]
    flags = {}
    prev = start
    for lab, f in steps:
        flags[f] = True
        cum = bridge_ratio(**flags)
        rows.append(("+ " + lab, cum, cum - prev, bridge_ratio(**{f: True}) - start))
        prev = cum
    bridge = pd.DataFrame(rows, columns=["step", "expected ratio (cumulative)", "change (cumulative)", "change (isolated, vs Lab 5)"])
    assert abs(bridge.iloc[-1, 1] - expected_twh(pipe, adj) / coal_twh) < 1e-9, "bridge does not end on the main case"
    return bridge


# ===========================================================================
# Part 2. Monte Carlo
# ===========================================================================
def beta_draw(mean, sd, size, g):
    """Draw probabilities from a Beta distribution with a given mean and standard deviation (method of moments)."""
    mean = np.clip(mean, 1e-3, 1 - 1e-3)
    sd = np.minimum(sd, 0.95 * np.sqrt(mean * (1 - mean)))
    k = mean * (1 - mean) / sd ** 2 - 1
    return g.beta(mean * k, (1 - mean) * k, size)


class MonteCarlo:
    """Holds everything the simulation needs (random numbers, capacity factors, probabilities)
    so that every scenario and sensitivity uses exactly the same draws."""

    def __init__(self, pipe, adj, build_rate, coal_gw_main, B_DRAW):
        self.pipe = pipe
        self.adj = adj
        self.build_rate = build_rate
        self.gw = pipe.gw.to_numpy()
        self.grp = pipe.grp.to_numpy()
        self.is_off = self.grp == "offshore"
        n_proj = len(self.gw)

        rng = np.random.default_rng(SEED)
        self.Z_off = rng.standard_normal(N)            # common shock for all offshore projects
        self.Z_rest = rng.standard_normal(N)           # common shock for onshore and solar
        self.E = rng.standard_normal((N, n_proj))      # individual shock of each project
        self.U_corr = self.uniforms(RHO["offshore"], RHO["rest"])
        self.U_ind = self.uniforms(0.0, 0.0)
        self.cf_draws = {k: rng.triangular(*v, N) for k, v in CF_RANGE.items()}   # triangular(low, mode, high)
        self.unit_cf = np.column_stack([self.cf_draws[g] for g in self.grp])
        self.coal_twh_draw = coal_gw_main * self.cf_draws["coal"] * B_DRAW * H_YEAR

        # uncertain sector build rates, shared by all projects of a technology
        self.g2 = np.random.default_rng(SEED + 1)
        self.br_draw = {t: beta_draw(build_rate[t], 0.10, N, self.g2) for t in ["onshore", "solar", "offshore"]}
        self.pipe_cf_draw = (self.unit_cf * pipe.exp_gw.to_numpy()).sum(axis=1) / pipe.exp_gw.sum()

    def uniforms(self, rho_off, rho_rest):
        """Correlated uniform numbers (Gaussian copula). A project is online if its number is below its probability."""
        latent_off = np.sqrt(rho_off) * self.Z_off[:, None] + np.sqrt(1 - rho_off) * self.E
        latent_rest = np.sqrt(rho_rest) * self.Z_rest[:, None] + np.sqrt(1 - rho_rest) * self.E
        return stats.norm.cdf(np.where(self.is_off, latent_off, latent_rest))

    def p_matrix(self, include_undated=False, vanguard=None, ontime=ON_TIME, off_cut=1.0, br_alt=None, drop=(), ncb=None):
        """Matrix of probabilities (draws x projects) for the Current plan. The options are used for sensitivities."""
        P = np.zeros((N, len(self.gw)))
        for j, r in self.pipe.iterrows():
            if r["name"] in drop:
                continue
            if r.is_off_ev:
                pm = r.p_main
                if vanguard is not None and r["name"].startswith("Norfolk Vanguard"):
                    pm = vanguard
                if ncb is not None and r["name"] in ("Nordsee 3 wind farm", "Delta Nordsee wind farm"):
                    pm = ncb                     # Nordseecluster B (used by the dashboard slider)
                if r.p_main < 0.9:
                    pm = pm * off_cut
                if pm == 0.0:
                    P[:, j] = 0.0
                else:
                    sd = 0.10 if pm < 0.9 else 0.03
                    P[:, j] = beta_draw(np.full(N, pm), sd, N, self.g2)
            elif r.Status == "construction" and r.p_main > 0:
                P[:, j] = P_CON
            else:
                scale = self.br_draw[r.grp] * ontime / (self.build_rate[r.grp] * ON_TIME)
                if br_alt is not None:
                    scale = scale * br_alt[r.grp] / self.build_rate[r.grp]
                pm = r.p_main
                if include_undated:
                    pm = pm + r.p_undated
                P[:, j] = np.clip(pm * scale, 0, 1)
        return P

    def p_full(self):
        """Full delivery: fixed probabilities, the same in every draw."""
        p = self.pipe.p_full.to_numpy() + 0.8 * (self.pipe.p_undated.to_numpy() > 0)
        return np.broadcast_to(p, (N, len(self.gw)))

    def run(self, P, U=None, basis="GEM", mask=None):
        """Simulate the pipeline. Returns the new GW and the new TWh in each of the N draws."""
        if U is None:
            U = self.U_corr
        on = (U < P).astype(float)            # 1 if the project is online in this draw
        if mask is not None:
            on = on * mask[None, :]
        if basis == "adjusted":
            a = self.adj
        else:
            a = np.ones(len(self.gw))
        return on @ (self.gw * a), (on * self.unit_cf) @ (self.gw * a) * H_YEAR     # @ = matrix product


def run_scenarios(mc, hist, coverage):
    """The three scenarios on both bases. Returns the summary table and the draws."""
    P_MAIN = mc.p_matrix()
    P_FULL = mc.p_full()
    boot_idx = np.random.default_rng(SEED + 2).integers(0, 10, size=(N, TARGET - NOW))
    last10 = hist.additions_GW.tail(10).to_numpy()
    SCEN = {}
    for basis in ["GEM", "adjusted"]:
        tr_gw = last10[boot_idx].sum(axis=1)
        if basis == "adjusted":
            tr_gw = tr_gw / coverage
        SCEN[("Track record", basis)] = (tr_gw, tr_gw * mc.pipe_cf_draw * H_YEAR)
        SCEN[("Current plan", basis)] = mc.run(P_MAIN, basis=basis)
        SCEN[("Full delivery", basis)] = mc.run(P_FULL, basis=basis)
    res = []
    for (name, basis), (ngw, ntwh) in SCEN.items():
        ratio = ntwh / mc.coal_twh_draw
        res.append({"scenario": name, "basis": basis, "new_GW_median": np.median(ngw),
                    "new_GW_p05": np.percentile(ngw, 5), "new_GW_p95": np.percentile(ngw, 95),
                    "ratio_median": np.median(ratio), "ratio_p05": np.percentile(ratio, 5), "ratio_p95": np.percentile(ratio, 95),
                    "P(ratio>=1)": (ratio >= 1).mean(), "implied_pace_GW_yr": np.median(ngw) / (TARGET - NOW)})
    scen = pd.DataFrame(res).set_index(["scenario", "basis"]).sort_index(level=1)
    ratio_draws = {k: v[1] / mc.coal_twh_draw for k, v in SCEN.items()}
    newgw_draws = {k: v[0] for k, v in SCEN.items()}
    return scen, SCEN, ratio_draws, newgw_draws, P_MAIN, P_FULL, boot_idx, last10


def ipcc(p):
    """IPCC likelihood scale."""
    if p >= 0.99:
        return "virtually certain"
    if p >= 0.9:
        return "very likely"
    if p >= 0.66:
        return "likely"
    if p >= 0.33:
        return "about as likely as not"
    if p >= 0.1:
        return "unlikely"
    if p >= 0.01:
        return "very unlikely"
    return "exceptionally unlikely"


def r05(p):
    """Round to the nearest 0.05."""
    return round(p * 20) / 20


# ===========================================================================
# Part 2. Criteria C1 and C2, RWE's guidance
# ===========================================================================
def criterion_c2(pace, built, years, coverage, need_new_gw):
    """Pace needed vs RWE's best 3-year pace, on three bases plus an acquisition check."""
    req = {"end of 2030 (5 years)": need_new_gw / 5, "31 March 2030 (4.25 years)": need_new_gw / 4.25}
    hist_pace = pd.DataFrame({
        "best 3-year average": [pace.loc["best 3-year average", "GEM-visible"], pace.loc["best 3-year average", "coverage-adjusted"],
                                sum(RWE_REPORTED_COMMISSIONED) / 2],
        "last 10 years": [pace.loc["last 10 years", "GEM-visible"], pace.loc["last 10 years", "coverage-adjusted"], np.nan],
    }, index=["GEM-visible", "coverage-adjusted", "RWE-reported (2024-25, all technologies)"])
    # drop every US asset commissioned before 2023 (mostly acquired)
    ex_us = built[~(built["Country/area"].eq("United States") & (built["Start year"] < 2023))]
    add_ex = pd.Series([ex_us.loc[ex_us["Start year"] == y, "mw_eq"].sum() / 1000 for y in years], index=years)
    hist_pace.loc["coverage-adjusted, excl. pre-2023 US assets", ["best 3-year average", "last 10 years"]] = [
        add_ex.rolling(3).mean().max() / coverage, add_ex.tail(10).mean() / coverage]
    for k, v in req.items():
        hist_pace[f"required / best ({k})"] = v / hist_pace["best 3-year average"]
    hist_pace["C2 pass (end-2030 timing)"] = hist_pace["required / best (end of 2030 (5 years))"] <= 1
    hist_pace["role"] = ["lower bound", "DECISIVE", "upper bound (incl. batteries)", "acquisition check"]

    best3_gem = pace.loc["best 3-year average", "GEM-visible"]
    req5 = req["end of 2030 (5 years)"]
    cov_star = best3_gem / req5            # C2 passes if and only if coverage <= cov_star
    cov_grid = pd.DataFrame({"coverage": np.round(np.arange(0.55, 0.751, 0.05), 2)})
    cov_grid["best 3-year pace, adjusted (GW/yr)"] = best3_gem / cov_grid.coverage
    cov_grid["required / best"] = req5 / cov_grid["best 3-year pace, adjusted (GW/yr)"]
    cov_grid["C2 pass"] = cov_grid["required / best"] <= 1
    print(f"pace needed {req5:.2f} GW/yr; C2 passes only if GEM covers {cov_star:.0%} of RWE or less (estimate {coverage:.0%})")
    return req, hist_pace, add_ex, cov_star, cov_grid


def guidance(pipe_cf, coal_twh):
    """RWE's 2026-2031 guidance, pro rata to 2030."""
    guid_pace = RWE_GUIDANCE_GW_2026_31 / 6
    guid_ratio = guid_pace * (TARGET - NOW) * pipe_cf * H_YEAR / coal_twh
    return guid_pace, guid_ratio


def criterion_c1(mc, scen, P_MAIN):
    """P(ratio >= 1) in the Current and Full delivery scenarios, and with only capacity online before 31 March 2030."""
    exit_mask = mc.pipe.in_exit.to_numpy().astype(float)
    r_exit = mc.run(P_MAIN, mask=exit_mask)[1] / mc.coal_twh_draw
    c1 = pd.DataFrame({
        "P(ratio>=1)": [scen.loc[("Current plan", "GEM"), "P(ratio>=1)"], scen.loc[("Current plan", "adjusted"), "P(ratio>=1)"],
                        (r_exit >= 1).mean()],
        "median ratio": [scen.loc[("Current plan", "GEM"), "ratio_median"], scen.loc[("Current plan", "adjusted"), "ratio_median"],
                         np.median(r_exit)],
    }, index=["Current plan, GEM-visible, end 2030", "Current plan, coverage-adjusted, end 2030",
              "Current plan, GEM-visible, online before 31 Mar 2030"])
    for basis, lab in [("GEM", "Full delivery, GEM-visible, end 2030"), ("adjusted", "Full delivery, coverage-adjusted, end 2030")]:
        c1.loc[lab] = [scen.loc[("Full delivery", basis), "P(ratio>=1)"], scen.loc[("Full delivery", basis), "ratio_median"]]
    c1["rounded"] = c1["P(ratio>=1)"].map(r05)
    c1["likelihood"] = c1["P(ratio>=1)"].map(ipcc)
    c1["C1 pass (P >= 0.66)"] = c1["P(ratio>=1)"] >= 0.66
    return c1, r_exit


# ===========================================================================
# Part 2. Benchmarks
# ===========================================================================
def iea_benchmark(hist, built, cap_now, coverage, newgw_draws):
    """RWE's 2030 wind + solar capacity vs IEA trajectories applied pro rata to its 2022 capacity."""
    iea_mult = {lab: v / GLOBAL_2022 for lab, v in IEA_2030.items()}
    iea_mult["Tripling / NZE (x3.0)"] = 3.0
    cap22 = hist.set_index("year").loc[2022, "capacity_GW"]
    old = built.loc[(built["Start year"] <= TARGET - 25) & ~(built["Retired year"] <= NOW), "mw_eq"].sum() / 1000
    rows = []
    for basis, k in [("GEM", 1.0), ("adjusted", 1 / coverage)]:
        for name in ["Track record", "Current plan", "Full delivery"]:
            cap30 = (cap_now - old) * k + newgw_draws[(name, basis)]
            row = {"basis": basis, "scenario": name, "RWE 2030 median (GW)": np.median(cap30)}
            for lab, m in iea_mult.items():
                row[f"P(>= {lab})"] = (cap30 >= cap22 * k * m).mean()
            rows.append(row)
    return pd.DataFrame(rows).set_index(["basis", "scenario"]), iea_mult, cap22, old


def necp_benchmark(mc, built, P_MAIN, P_FULL):
    """RWE's EU wind and solar growth vs the EU member states' NECP multiples."""
    tech2 = {"solar": "solar", "onshore": "wind", "offshore": "wind"}
    b_eu = built[built["Country/area"].isin(EU27)].copy()
    b_eu["t2"] = b_eu.grp.map(tech2)
    rows = []
    for t2, mult in NECP_MULT.items():
        alive24 = b_eu[(b_eu.t2 == t2) & (b_eu["Start year"] <= 2024) & ~(b_eu["Retired year"] <= 2024)]
        cap24 = alive24.mw_eq.sum() / 1000
        old30 = alive24.loc[alive24["Start year"] <= TARGET - 25, "mw_eq"].sum() / 1000
        added25 = b_eu.loc[(b_eu.t2 == t2) & (b_eu["Start year"] == 2025), "mw_eq"].sum() / 1000
        m_t = (mc.pipe["Country/area"].isin(EU27) & mc.pipe.grp.map(tech2).eq(t2)).to_numpy().astype(float)
        for name, P_ in [("Current plan", P_MAIN), ("Full delivery", P_FULL)]:
            cap30 = cap24 + added25 - old30 + mc.run(P_, basis="GEM", mask=m_t)[0]
            rows.append({"technology": t2, "scenario": name, "RWE EU 2024 (GW)": cap24,
                         "NECP benchmark 2030 (GW)": cap24 * mult, "RWE EU 2030 median (GW)": np.median(cap30),
                         "RWE multiple": np.median(cap30) / cap24, "EU multiple": mult,
                         "P(RWE >= benchmark)": (cap30 >= cap24 * mult).mean()})
    return pd.DataFrame(rows).set_index(["technology", "scenario"])


# ===========================================================================
# Part 2. What would change the verdict, sensitivities, track record variants, back-test
# ===========================================================================
def verdict_triggers(mc, SCEN, ratio_draws, guid_ratio, need_new_gw):
    """Extra certain GW needed for C1, and the effect of Vanguard, the undated pipeline and RWE's guidance."""
    cp_twh = SCEN[("Current plan", "GEM")][1]

    def ratio_with_extra(x_gw):
        return (cp_twh + x_gw * mc.pipe_cf_draw * H_YEAR) / mc.coal_twh_draw

    grid_x = np.arange(0, 15.01, 0.1)
    x_c1 = next(x for x in grid_x if (ratio_with_extra(x) >= 1).mean() >= 0.66)
    x_med = next(x for x in grid_x if np.median(ratio_with_extra(x)) >= 1)
    base = ratio_draws[("Current plan", "GEM")]
    r_fid = mc.run(mc.p_matrix(vanguard=0.95))[1] / mc.coal_twh_draw
    r_und = mc.run(mc.p_matrix(include_undated=True))[1] / mc.coal_twh_draw
    r_both = mc.run(mc.p_matrix(include_undated=True, vanguard=0.95))[1] / mc.coal_twh_draw
    flip = pd.DataFrame([
        ("Current plan (base)", np.median(base), (base >= 1).mean()),
        ("Norfolk Vanguard fully online by 2030 for sure (p = 0.95)", np.median(r_fid), (r_fid >= 1).mean()),
        ("Undated onshore/solar dated at sector rates", np.median(r_und), (r_und >= 1).mean()),
        ("Both of the above", np.median(r_both), (r_both >= 1).mean()),
        (f"+ {x_med:.1f} GW of extra near-certain capacity (illustrative) (median = 1)", 1.0, float((ratio_with_extra(x_med) >= 1).mean())),
        (f"+ {x_c1:.1f} GW of extra near-certain capacity (illustrative) (C1 passes)", float(np.median(ratio_with_extra(x_c1))),
         float((ratio_with_extra(x_c1) >= 1).mean())),
        ("RWE guidance 2026-31 pro rata, all wind + solar (expected value)", guid_ratio, np.nan),
    ], columns=["what changes", "median ratio", "P(ratio>=1)"]).set_index("what changes")
    print(f"C1 needs about {x_c1:.1f} GW of extra dated wind + solar ({x_c1 / (TARGET - NOW):.1f} GW/yr)")
    return flip, x_c1, x_med


def sensitivities(mc, eu, cand, op, ratio_draws, P_MAIN, r_exit, undated_no_path, B, B_GEN, B_DRAW,
                  coal_gw_main, coal_gw_noeems, coal_gw_nogkm, coal_twh, build_rate):
    """Change one assumption at a time on the Current plan (GEM-visible basis)."""
    rows = []
    cd = mc.coal_twh_draw

    def add(label, ratio):
        rows.append({"case": label, "ratio_median": float(np.median(ratio)), "P(ratio>=1)": float((ratio >= 1).mean())})

    add("Base case", ratio_draws[("Current plan", "GEM")])
    add("Coverage-adjusted basis (onshore/solar ÷ 0.64)", ratio_draws[("Current plan", "adjusted")])
    add("Undated onshore/solar included", mc.run(mc.p_matrix(include_undated=True))[1] / cd)
    add("Undated included, except those checked with no path to 2030",
        mc.run(mc.p_matrix(include_undated=True, drop=undated_no_path))[1] / cd)
    add("Norfolk Vanguard p = 0.45 (one year of delay is likely)", mc.run(mc.p_matrix(vanguard=0.45))[1] / cd)
    add("Norfolk Vanguard p = 0.9", mc.run(mc.p_matrix(vanguard=0.9))[1] / cd)
    add("Norfolk Vanguard p = 0.60 (pre-FID value, report of 8 Nov 2026)", mc.run(mc.p_matrix(vanguard=0.60))[1] / cd)
    sol_out = (mc.grp == "solar") & ~mc.pipe["Country/area"].isin(EUROPE).to_numpy()
    online = (mc.U_corr < P_MAIN).astype(float)
    extra_twh = (online * sol_out[None, :]) @ mc.gw * (0.23 - CF_MODE["solar"]) * H_YEAR
    add("Solar outside Europe at CF 0.23 instead of 0.15", (mc.run(P_MAIN)[1] + extra_twh) / cd)
    add("Only capacity online before 31 Mar 2030", r_exit)
    add("Germany + Netherlands pipeline only", mc.run(P_MAIN, mask=mc.pipe.de_nl.to_numpy().astype(float))[1] / cd)
    add("Slippage factor 0.6 instead of 0.8", mc.run(mc.p_matrix(ontime=0.6))[1] / cd)
    br_europe = build_rates(eu)
    print("Europe-only build rates:", {k: round(v, 2) for k, v in br_europe.items()})
    add("Europe-only build rates", mc.run(mc.p_matrix(br_alt=br_europe))[1] / cd)
    add("RWE's own per-unit build rate (0.67, optimistic)", mc.run(mc.p_matrix(br_alt={t: 0.67 for t in build_rate}))[1] / cd)
    cf_coal = mc.cf_draws["coal"]
    add("B fixed at its point estimate", mc.run(P_MAIN)[1] / (coal_gw_main * cf_coal * B * H_YEAR))
    add("Output calibrated on 2022 generation (B_gen instead of B)", mc.run(P_MAIN)[1] / (coal_gw_main * cf_coal * B_GEN * H_YEAR))
    add("Coal CF not calibrated (0.50 instead of 0.50 x B)", mc.run(P_MAIN)[1] / (coal_gw_main * cf_coal * H_YEAR))
    add("Without Eemshaven (Lab 5 / biomass conversion)", mc.run(P_MAIN)[1] / (coal_gw_noeems * cf_coal * B_DRAW * H_YEAR))
    add("GKM excluded (operational control)", mc.run(P_MAIN)[1] / (coal_gw_nogkm * cf_coal * B_DRAW * H_YEAR))
    add("Independent projects (rho = 0)", mc.run(P_MAIN, U=mc.U_ind)[1] / cd)
    gas_gw_now = op.loc[op.Type == "oil/gas", "mw_eq"].sum() / 1000
    add("Full fossil exit (coal + all gas)",
        mc.run(P_MAIN)[1] / ((coal_gw_main * cf_coal + gas_gw_now * mc.cf_draws["gas"]) * B_DRAW * H_YEAR))
    sens = pd.DataFrame(rows).set_index("case")

    # horizon 2035 (expected value only)
    c35 = cand.copy()
    has_ev = c35.evidence.ne("")
    p35 = np.where(has_ev & c35.cod.le(TARGET), c35.p_main, np.where(has_ev & c35.cod.between(TARGET + 1, 2035), 0.6, 0.0))
    p35_rule = np.select([c35.Status.eq("construction"), c35["Start year"] <= 2035], [P_CON, c35.grp.map(build_rate) * ON_TIME], 0.0)
    p35 = np.where(~has_ev & ~c35.grp.eq("offshore"), p35_rule, p35)
    twh35 = float((p35 * c35.gw * c35.grp.map(CF_MODE)).sum() * H_YEAR)
    sens.loc["Horizon 2035 (expected value, AR7 projects included)"] = [twh35 / coal_twh, np.nan]
    sens["P_rounded"] = sens["P(ratio>=1)"].map(lambda p: r05(p) if pd.notna(p) else np.nan)
    return sens


def track_record_variants(mc, hist, add_ex, boot_idx, coverage):
    """Track record scenario without acquired US assets, and with a block bootstrap of 3 consecutive years."""
    def block_boot(series, n_years, block=3, seed=SEED + 11):
        g = np.random.default_rng(seed)
        v = series.to_numpy()
        starts = g.integers(0, len(v) - block + 1, size=(N, int(np.ceil(n_years / block))))
        pieces = [v[starts + k][:, :, None] for k in range(block)]
        return np.concatenate(pieces, axis=2).reshape(N, -1)[:, :n_years].sum(axis=1)

    rows = []
    for lab, series in [("all assets (main)", hist.additions_GW.tail(10)), ("excl. pre-2023 US assets", add_ex.tail(10))]:
        iid = series.to_numpy()[boot_idx].sum(axis=1)
        for meth, draw in [("i.i.d. bootstrap", iid), ("block bootstrap (3 yrs)", block_boot(series, TARGET - NOW))]:
            for basis, k in [("GEM", 1.0), ("adjusted", 1 / coverage)]:
                r_ = draw * k * mc.pipe_cf_draw * H_YEAR / mc.coal_twh_draw
                rows.append({"history": lab, "method": meth, "basis": basis, "ratio_median": np.median(r_),
                             "ratio_p05": np.percentile(r_, 5), "ratio_p95": np.percentile(r_, 95), "P(ratio>=1)": (r_ >= 1).mean()})
    return pd.DataFrame(rows).set_index(["history", "method", "basis"])


def backtest(hist):
    """Rolling back-test of 90% prediction bands for a linear trend and a naive drift, 1 to 3 years ahead."""
    def drift_forecast(train, h, level=0.90):
        y = train.to_numpy(float)
        d = np.diff(y)
        k = min(4, len(d))
        hh = np.arange(1, h + 1)
        mean = y[-1] + d[-k:].mean() * hh
        half = stats.t.ppf(0.5 + level / 2, df=len(d) - 1) * d.std(ddof=1) * np.sqrt(hh + hh ** 2 / k)
        return mean, mean - half, mean + half

    def linear_forecast(train_years, train, h, level=0.90):
        x = train_years.to_numpy(float)
        y = train.to_numpy(float)
        X = np.column_stack([np.ones_like(x), x - x.mean()])
        XtX = np.linalg.inv(X.T @ X)
        b = XtX @ X.T @ y
        s_ = np.sqrt(((y - X @ b) ** 2).sum() / (len(y) - 2))
        fut_x = np.arange(x.max() + 1, x.max() + 1 + h)
        X0 = np.column_stack([np.ones(h), fut_x - x.mean()])
        half = stats.t.ppf(0.5 + level / 2, len(y) - 2) * s_ * np.sqrt(1 + np.einsum("ij,jk,ik->i", X0, XtX, X0))
        return X0 @ b, X0 @ b - half, X0 @ b + half

    rows = []
    for i in range(10, len(hist)):
        tr = hist.iloc[:i]
        for m in ["linear", "drift"]:
            if m == "linear":
                _, lo, hi = linear_forecast(tr.year, tr.capacity_GW, 3)
            else:
                _, lo, hi = drift_forecast(tr.capacity_GW, 3)
            for h in range(3):
                j = i + h
                if j < len(hist):
                    yv = hist.capacity_GW.iloc[j]
                    rows.append({"model": m, "h": h + 1, "inside": lo[h] <= yv <= hi[h]})
    roll = pd.DataFrame(rows).pivot_table(index="model", columns="h", values="inside", aggfunc="mean")
    roll.columns = [f"coverage h={c} (nominal 0.90)" for c in roll.columns]
    return roll


# ===========================================================================
# Part 3. Extensions
# ===========================================================================
class Fossil2030:
    """2030 projection of RWE's fossil output, emissions and intensity (used for the SBTi test and the levers)."""

    def __init__(self, rwe, op, coal, built, hist, cap_now, old, B, B_DRAW, modelled):
        self.coal = coal
        self.B_DRAW = B_DRAW
        self.int_target = INT_2022 * (1 - SBTI_CUT)
        self.gas_gw_now = op[op.Type == "oil/gas"].mw_eq.sum() / 1000
        gas_pipe = rwe[(rwe.Type == "oil/gas") & rwe.Status.isin(["pre-construction", "construction"]) & ~(rwe["Start year"] > TARGET)]
        self.new_gas_gw = gas_pipe.mw_eq.sum() / 1000
        re_now_cf = np.average(built.grp.map(CF_MODE).fillna(0.26), weights=built.mw_eq)
        k_re = RE_OUTPUT_2022 / (hist.set_index("year").loc[2022, "capacity_GW"] * re_now_cf * H_YEAR)
        self.existing_re_2030 = (cap_now - old) * re_now_cf * H_YEAR * k_re
        for yv in [2023, 2025]:      # check the model against RWE's published intensity
            mt_m, twh_m = modelled(yv)
            re_y = hist.set_index("year").loc[yv, "capacity_GW"] * re_now_cf * H_YEAR * k_re
            print(f"model check {yv}: intensity {B * mt_m / (B * twh_m + re_y + OTHER_RE_TWH):.2f} "
                  f"vs published {INT_PUBLISHED[yv]:.2f}")

    def fossil(self, case="contract", gas_cf=0.45):
        """Fossil output (TWh) and emissions (Mt) in 2030, as arrays of N draws (B is uncertain)."""
        c = self.coal
        if case == "contract":
            c = c[c.close_contract > TARGET]
            cf = np.full(len(c), CF_MODE["coal"])
        else:
            c = c[c.close_reserve > TARGET]
            if case == "reserve":
                cf = np.where(c.is_reserve_unit, RESERVE_CF, CF_MODE["coal"])
            else:
                cf = np.full(len(c), CF_MODE["coal"])
        coal_twh = float((c.coal_mw / 1000 * cf).sum() * H_YEAR)
        coal_mt = float((c.coal_mw / 1000 * cf * c.coal_kind.map(EF)).sum() * H_YEAR)
        gas_twh = (self.gas_gw_now + self.new_gas_gw) * gas_cf * H_YEAR
        return self.B_DRAW * (coal_twh + gas_twh), self.B_DRAW * (coal_mt + gas_twh * EF["gas"])

    def generation(self, f_twh, new_twh):
        return f_twh + self.existing_re_2030 + OTHER_RE_TWH + new_twh


def intensity_gap(f30, SCEN):
    """2030 intensity, P(on track) and emission gap (projected - target emissions) by scenario and coal case."""
    rows = []
    for name in ["Track record", "Current plan", "Full delivery"]:
        new_twh = SCEN[(name, "GEM")][1]
        for case, lab in [("contract", "contract 2030"), ("reserve", "reserve to 2033 (dispatched at 10%)"),
                          ("reserve_worst", "reserve to 2033 (worst case, runs like today)")]:
            f_twh, f_mt = f30.fossil(case)
            generation = f30.generation(f_twh, new_twh)
            inten = f_mt / generation
            gap_mt = f_mt - f30.int_target * generation
            rows.append({"scenario": name, "coal case": lab, "emissions_Mt": float(np.median(f_mt)),
                         "generation_TWh": float(np.median(generation)),
                         "intensity_t_MWh": float(np.median(inten)), "intensity_p05": float(np.percentile(inten, 5)),
                         "intensity_p95": float(np.percentile(inten, 95)), "P(on track)": float((inten <= f30.int_target).mean()),
                         "target": f30.int_target, "target_emissions_Mt": float(np.median(f30.int_target * generation)),
                         "emission_gap_Mt": float(np.median(gap_mt)), "emission_gap_p05": float(np.percentile(gap_mt, 5)),
                         "emission_gap_p95": float(np.percentile(gap_mt, 95))})
    gap = pd.DataFrame(rows)
    gap["status"] = np.where(gap["P(on track)"] >= 0.66, "on track (likely)",
                             np.where(gap["P(on track)"] >= 0.33, "borderline", "off track"))
    return gap


def sbti_model_free(int_target):
    """Trend of RWE's published intensities, and the yearly decline the target requires from 2025."""
    pub = pd.Series(INT_PUBLISHED)
    yv_ = pub.index.to_numpy(float)
    iv_ = pub.to_numpy()
    lin = np.polyfit(yv_, iv_, 1)
    loglin = np.polyfit(yv_, np.log(iv_), 1)
    return pd.Series({
        "2030, linear trend of published intensities": np.polyval(lin, TARGET),
        "2030, constant % decline (log-linear trend)": float(np.exp(np.polyval(loglin, TARGET))),
        "observed yearly change 2022-2025 (%)": 100 * ((pub[2025] / pub[2022]) ** (1 / 3) - 1),
        "required yearly change 2025-2030 (%)": 100 * ((int_target / pub[2025]) ** (1 / (TARGET - 2025)) - 1),
        "SBTi target 2030": int_target,
    })


def emission_paths(f30, B):
    """Yearly Scope 1 emissions 2026-2030 under the law and under the reserve option."""
    coal = f30.coal
    rows = []
    for name in ["Track record", "Current plan", "Full delivery"]:
        for case, lab in [("contract", "contract 2030"), ("reserve", "reserve to 2033 (dispatched at 10%)")]:
            for y in np.arange(NOW + 1, TARGET + 1):
                if case == "contract":
                    c = coal[coal.close_contract > y]
                else:
                    c = coal[coal.close_reserve > y]
                cf = np.where((case == "reserve") & c.is_reserve_unit & (y >= TARGET), RESERVE_CF, CF_MODE["coal"])
                coal_mt = float((c.coal_mw / 1000 * cf * c.coal_kind.map(EF)).sum() * H_YEAR)
                gas_gw_y = f30.gas_gw_now + (f30.new_gas_gw if y >= TARGET else 0)
                gas_mt = gas_gw_y * (0.40 + 0.05 * (y >= TARGET)) * H_YEAR * EF["gas"]
                rows.append({"scenario": name, "case": lab, "year": int(y), "Mt": B * (coal_mt + gas_mt)})
    return pd.DataFrame(rows)


def carbon_cost_ratio(gap, reported):
    """Gross carbon cost / EBITDA in 2025 and 2030 at each carbon price."""
    rows = []
    for p in PRICES:
        row = {"carbon price €/t": p, "2025 reported / EBITDA 2025": reported[2025] * p / 1000 / EBITDA_2025}
        for lab in ["contract 2030", "reserve to 2033 (dispatched at 10%)"]:
            mt = gap[(gap.scenario == "Current plan") & (gap["coal case"] == lab)].emissions_Mt.iloc[0]
            row[f"2030 {lab} / EBITDA 2027 guidance"] = mt * p / 1000 / EBITDA_2027
        rows.append(row)
    return pd.DataFrame(rows).set_index("carbon price €/t")


def carbon_bill(em_paths, anchor):
    """Gross yearly carbon bill 2026-2030 at flat prices and on an illustrative rising path."""
    years = np.arange(NOW + 1, TARGET + 1)
    rising = dict(zip(years, np.linspace(RISING_START, RISING_END, len(years))))
    rows = []
    for lab in ["contract 2030", "reserve to 2033 (dispatched at 10%)"]:
        d = em_paths[(em_paths.scenario == "Current plan") & (em_paths.case == lab)]
        for _, r in d.iterrows():
            mt = r.Mt * anchor
            row = {"coal case": lab, "year": r.year, "Scope 1 Mt": mt}
            for p in PRICES:
                row[f"bn€ at €{p}/t"] = mt * p / 1000
            row["rising price (€/t)"] = rising[r.year]
            row["bn€ rising path"] = mt * rising[r.year] / 1000
            rows.append(row)
    bill = pd.DataFrame(rows)
    total = bill.groupby("coal case")[[c for c in bill.columns if c.startswith("bn€")]].sum()
    total.loc["extra cost of the reserve"] = total.loc["reserve to 2033 (dispatched at 10%)"] - total.loc["contract 2030"]
    return bill, total


def firm_capacity(pipe, coal_gw_main, new_gas_gw):
    """Firm capacity lost with coal vs gained from new wind, solar and gas (GB de-rating factors as a proxy)."""
    exp_all = pipe.groupby("grp").exp_gw.sum()
    exp_denl = pipe[pipe.de_nl].groupby("grp").exp_gw.sum()
    firm_re = sum(exp_all.get(k, 0) * CREDIT[k] for k in ["offshore", "onshore", "solar"])
    firm_re_denl = sum(exp_denl.get(k, 0) * CREDIT[k] for k in ["offshore", "onshore", "solar"])
    firm_lost = coal_gw_main * CREDIT["coal"]
    firm_gas = new_gas_gw * CREDIT["gas"]
    return pd.Series({"firm capacity lost (coal)": firm_lost, "firm from new wind/solar (expected, worldwide)": firm_re,
                      "of which in Germany + Netherlands": firm_re_denl,
                      "firm from new H2-ready gas (GEM pipeline <= 2030)": firm_gas,
                      "net firm gap in DE + NL (GW)": firm_lost - firm_re_denl - firm_gas})


def decarbonization_levers(f30, mc, SCEN, x_c1):
    """Effect of each lever on 2030 emissions, intensity, emission gap and carbon cost (Current plan, law)."""
    def lever_2030(case="contract", gas_cf=0.45, extra_gw=0.0):
        f_twh, f_mt = f30.fossil(case, gas_cf)
        new_twh = SCEN[("Current plan", "GEM")][1] + extra_gw * mc.pipe_cf_draw * H_YEAR
        generation = f30.generation(f_twh, new_twh)
        return f_mt, generation, f_mt / generation, f_mt - f30.int_target * generation

    levers_def = [
        ("Base: Current plan, coal closed by law, gas CF 0.45", dict()),
        ("L1: + 6.3 GW of dated wind and solar (close the replacement gap)", dict(extra_gw=x_c1)),
        ("L2: gas run as backup (CF 0.30 instead of 0.45)", dict(gas_cf=0.30)),
        ("L3 (avoided risk): reserve to 2033 instead of the law", dict(case="reserve")),
        ("L1 + L2 together", dict(extra_gw=x_c1, gas_cf=0.30)),
    ]
    base_mt = lever_2030()[0]
    rows = []
    for lab, kw in levers_def:
        mt, gen_, inten, gap_mt = lever_2030(**kw)
        saved = base_mt - mt
        row = {"lever": lab, "emissions 2030 (Mt)": np.median(mt), "generation 2030 (TWh)": np.median(gen_),
               "intensity (t/MWh)": np.median(inten), "emission gap vs SBTi (Mt)": np.median(gap_mt),
               "P(on track)": (inten <= f30.int_target).mean(), "emissions avoided vs base (Mt)": np.median(saved)}
        for p in [82, 100, 150]:
            row[f"carbon cost saved at €{p}/t (bn€/yr)"] = np.median(saved) * p / 1000
        rows.append(row)
    levers = pd.DataFrame(rows).set_index("lever")

    def gas_cf_needed(extra_gw):
        for gcf_ in np.arange(0.45, 0.0, -0.01):
            if np.median(lever_2030(gas_cf=gcf_, extra_gw=extra_gw)[2]) <= f30.int_target:
                return round(float(gcf_), 2)
        return np.nan

    needed = {"identifiable pipeline only": gas_cf_needed(0.0), f"with + {x_c1:.1f} GW (L1)": gas_cf_needed(x_c1)}
    print("gas capacity factor needed for the median 2030 intensity to reach the SBTi target:", needed)
    return levers, needed
