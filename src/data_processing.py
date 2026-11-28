"""
data_processing.py
Loading the GEM tracker, cleaning it, and building the tables we need for Europe and for RWE:
ownership shares, RWE's coal units, its wind and solar history, and its pipeline checked against public evidence.
"""
import re

import numpy as np
import pandas as pd

from src.config import (DATA_DIR, ROOT, TECH, RE, FOSSIL, PIPE_STATUS, EUROPE, CF_MODE, H_YEAR, TARGET, NOW,
                        ON_TIME, P_CON, PEERS, EEMS_COAL_SHARE, RWE_REPORTED_2024)

COLS = ["Type", "Country/area", "Region", "Subregion", "Plant / Project name", "Unit / Phase name",
        "Capacity (MW)", "Status", "Start year", "Retired year", "Technology",
        "Fuel (combustion only)", "Owner(s)", "Parent(s)", "Latitude", "Longitude", "GEM unit/phase ID"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_gem():
    """Read the GEM Global Integrated Power Tracker. The first run saves a faster pickle copy next to the Excel file."""
    hits = sorted(DATA_DIR.glob("Global*Integrated*Power*.xlsx")) + sorted(ROOT.glob("Global*Integrated*Power*.xlsx"))
    assert hits, "put the GEM 'Global Integrated Power' xlsx in data/"
    xlsx = hits[0]
    cache = xlsx.with_suffix(".pkl")
    if cache.exists() and cache.stat().st_mtime > xlsx.stat().st_mtime:
        gipt = pd.read_pickle(cache)
    else:
        gipt = pd.read_excel(xlsx, sheet_name="Power facilities")
        gipt.to_pickle(cache)

    gipt = gipt[COLS].copy()
    gipt["Unit / Phase name"] = gipt["Unit / Phase name"].astype(str)
    gipt["grp"] = gipt["Technology"].map(TECH)                       # onshore / offshore / solar
    gipt["coal_kind"] = np.where(gipt["Fuel (combustion only)"].fillna("").str.contains("lignite"),
                                 "lignite", "hard coal")
    print(f"{xlsx.name}: {len(gipt):,} units, {gipt['Country/area'].nunique()} countries")
    return gipt


def europe(gipt):
    """Units located in EU-27 + UK + Norway + Switzerland."""
    eu = gipt[gipt["Country/area"].isin(EUROPE)].copy()
    print(f"Europe (EU-27 + UK + NO + CH): {len(eu):,} units")
    return eu


# ---------------------------------------------------------------------------
# Probability that a project is built (sector rule)
# ---------------------------------------------------------------------------
def build_rates(df):
    """Share of the MW of each technology that reached operation since 2015, out of all the MW
    that either reached operation or was cancelled / shelved."""
    ren = df[df.Type.isin(RE) & df.grp.isin(["offshore", "onshore", "solar"])]
    reached_operation = ren.Status.isin(["operating", "retired"]) & (ren["Start year"] >= 2015)
    abandoned = ren.Status.str.startswith(("cancelled", "shelved"))
    rates = {}
    for t in ["offshore", "onshore", "solar"]:
        mw_built = ren.loc[reached_operation & ren.grp.eq(t), "Capacity (MW)"].sum()
        mw_resolved = ren.loc[(reached_operation | abandoned) & ren.grp.eq(t), "Capacity (MW)"].sum()
        rates[t] = mw_built / mw_resolved
    return rates


def generic_p(df, build_rate, include_undated=False, target=TARGET):
    """Probability that each project is online by `target`: 0.95 under construction,
    build rate x 0.8 if dated pre-construction, half of that if dated announced, 0 if undated."""
    sy = df["Start year"]
    base = df.grp.map(build_rate).fillna(0) * ON_TIME
    # np.select checks the conditions in order and gives the value of the first one that is true
    p = np.select([df.Status.eq("construction") & ~(sy > target),
                   df.Status.eq("pre-construction") & (sy <= target),
                   df.Status.eq("announced") & (sy <= target),
                   df.Status.eq("pre-construction") & sy.isna() & include_undated,
                   df.Status.eq("announced") & sy.isna() & include_undated],
                  [P_CON, base, 0.5 * base, base, 0.5 * base], 0.0)
    pipe_mask = df.Type.isin(RE) & df.Status.isin(PIPE_STATUS) & df.grp.notna()
    return pd.Series(np.where(pipe_mask, p, 0.0), index=df.index)


def expected_pipeline_twh(df, build_rate, **kw):
    """Expected yearly output (TWh) of the wind and solar pipeline in df: probability x GW x capacity factor."""
    if "w" in df:
        w = df["w"]            # ownership share, when we look at a company
    else:
        w = 1.0
    p = generic_p(df, build_rate, **kw)
    gw = df["Capacity (MW)"] / 1000 * w
    cf = df.grp.map(CF_MODE).fillna(0)
    return float((p * gw * cf).sum() * H_YEAR)


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------
def equity_share(owner, parent, rx):
    """Share of the company in a unit. GEM writes owners like 'RWE AG [51%]; NBIM [49%]'."""
    if re.search(rx, str(parent)):          # use the parent column first (already consolidated)
        txt = parent
    else:
        txt = owner
    parts = [p.strip() for p in str(txt).split(";") if p.strip()]
    shares = []
    for p in parts:
        if re.search(rx, p):
            m = re.search(r"\[([\d.]+)%\]", p)       # look for a percentage in square brackets
            if m is None:
                return 1 / len(parts)               # no percentage: equal split between owners
            shares.append(float(m.group(1)) / 100)
    return min(sum(shares), 1.0)


def company_units(rx, df):
    """All units where the company appears, with its share (w) and its equity MW (mw_eq)."""
    found = df["Owner(s)"].fillna("").str.contains(rx) | df["Parent(s)"].fillna("").str.contains(rx)
    out = df[found].copy()
    out["w"] = [equity_share(o, p, rx) for o, p in zip(out["Owner(s)"], out["Parent(s)"])]
    out["mw_eq"] = out["Capacity (MW)"] * out["w"]
    return out


# ---------------------------------------------------------------------------
# Europe's coal fleet
# ---------------------------------------------------------------------------
def europe_coal(eu):
    """Operating coal units in Europe (units whose retirement year has passed are dropped)."""
    coal_eu = eu[(eu.Type == "coal") & (eu.Status == "operating")].copy()
    stale = coal_eu["Retired year"] <= 2025
    print(f"operating coal units with a retirement year <= 2025 (dropped): {stale.sum()} "
          f"({coal_eu.loc[stale, 'Capacity (MW)'].sum() / 1000:.1f} GW)")
    return coal_eu[~stale]


# ---------------------------------------------------------------------------
# RWE: audit and corrections
# ---------------------------------------------------------------------------
def rwe_units(gipt):
    """All RWE units in the world, plus the Eemshaven correction. Returns (rwe, raw audit, eems)."""
    rwe = company_units(PEERS["RWE"], gipt)

    built_re = rwe[rwe.Type.isin(RE) & rwe.Status.isin(["operating", "retired"])]
    pipe_re = rwe[rwe.Type.isin(RE) & rwe.Status.isin(PIPE_STATUS)]
    audit = pd.Series({
        "units linked to RWE": len(rwe),
        "share with capacity": rwe["Capacity (MW)"].notna().mean(),
        "share with parent recorded": rwe["Parent(s)"].notna().mean(),
        "share with an RWE entity in the owner column": rwe["Owner(s)"].fillna("").str.contains("RWE").mean(),
        "share of built wind/solar MW with start year":
            built_re.loc[built_re["Start year"].notna(), "mw_eq"].sum() / built_re["mw_eq"].sum(),
        "share of operating fossil units with retirement date":
            rwe.loc[rwe.Type.isin(FOSSIL) & (rwe.Status == "operating"), "Retired year"].notna().mean(),
        "share of RWE wind/solar pipeline MW with a start year":
            pipe_re.loc[pipe_re["Start year"].notna(), "mw_eq"].sum() / pipe_re["mw_eq"].sum(),
    })
    gem_ws_2024 = built_re.loc[(built_re["Start year"] <= 2024) & ~(built_re["Retired year"] <= 2024), "mw_eq"].sum() / 1000

    # Manual correction: Eemshaven is RWE's plant, although GEM lists Essent / E.ON
    eems = gipt[gipt["Plant / Project name"].eq("Eemshaven power station") & gipt.Type.eq("coal")].copy()
    eems["w"] = 1.0
    eems["mw_eq"] = eems["Capacity (MW)"]
    rwe = pd.concat([rwe, eems])
    rwe["corrected"] = rwe.index.isin(eems.index)   # flag the rows added by hand
    print(f"added Eemshaven: {eems['Capacity (MW)'].sum():.0f} MW in GEM (owner in GEM: {eems['Owner(s)'].iloc[0]})")

    audit_table = pd.DataFrame([
        ("Ownership coverage", f"{audit['share with parent recorded']:.0%} of units have a parent",
         "98% name an RWE entity as owner", "RWE kept; equity shares read from GEM's percentages"),
        ("Wind + solar coverage", f"{gem_ws_2024:.1f} GW visible at end 2024",
         f"RWE reports {RWE_REPORTED_2024:.1f} GW (Annual Report 2024)", "results on two bases: GEM-visible and coverage-adjusted"),
        ("Eemshaven coal plant", f"listed under {eems['Owner(s)'].iloc[0][:30]}...",
         "owned by RWE, ~25% biomass", "added at 100%, 75% counted as coal"),
        ("Lignite closing dates", "Neurath F and G retire in 2033",
         "lignite power ends on 31 March 2030 by law", "main case = law; 2033 reserve as a sensitivity"),
        ("Stale status", "Weisweiler F 'operating' with retirement year 2024", "closed", "dropped"),
        ("Pipeline dates", f"{audit['share of RWE wind/solar pipeline MW with a start year']:.0%} of pipeline MW dated",
         "most projects have no public date", "undated projects excluded from the main case, tested as a sensitivity"),
        ("Offshore statuses", "several projects still 'pre-construction'",
         "under construction, sold or after 2030 (press releases)", "every offshore project checked by hand (Part 2.6)"),
    ], columns=["issue", "what GEM shows", "what we know", "what we do"])
    return rwe, audit, audit_table


def rwe_portfolio(rwe):
    """RWE's operating capacity mix and its coal units with their closing dates (law and reserve option)."""
    op = rwe[(rwe.Status == "operating") & ~(rwe["Retired year"] <= 2025)].copy()
    op["fuel"] = np.select([op.Type.eq("coal"), op.Type.eq("oil/gas"), op.Type.eq("wind"),
                            op.Type.eq("utility-scale solar")], ["coal", "gas", "wind", "solar"], "other")
    mix = op.groupby("fuel")["mw_eq"].sum().div(1000).reindex(["coal", "gas", "wind", "solar", "other"]).fillna(0)
    print("RWE operating capacity in GEM, equity share (GW):", mix.round(2).to_dict(), f"| total {mix.sum():.1f} GW")

    coal = op[op.Type == "coal"].copy()
    coal["kind"] = coal["coal_kind"]
    coal["coal_mw"] = coal["mw_eq"] * np.where(coal.corrected, EEMS_COAL_SHARE, 1.0)
    coal["plant"] = coal["Plant / Project name"].str.replace(" power station", "").str.replace(" (Mannheim)", "")
    unit_name = (coal["Unit / Phase name"].str.replace("Unit ", "").str.replace("Mannheim ", "")
                 .str.replace("Phase ", ""))
    coal["label"] = coal["plant"] + " " + unit_name
    # closing year under the law: lignite at the latest in 2030, other units at their GEM date (2030 if none)
    is_lignite = coal.kind.eq("lignite")
    coal["close_contract"] = np.where(is_lignite, np.minimum(coal["Retired year"].fillna(2030), 2030),
                                      coal["Retired year"].fillna(2030))
    # reserve option: the three 1 GW-class units stay available until the end of 2033
    coal["is_reserve_unit"] = coal.label.isin(["Niederaussem K", "Neurath F", "Neurath G"])
    coal["close_reserve"] = np.where(coal.is_reserve_unit, 2033, coal["close_contract"])
    print(f"coal to close (equity, coal part): {coal.coal_mw.sum() / 1000:.2f} GW "
          f"(of which Eemshaven {coal.loc[coal.corrected, 'coal_mw'].sum() / 1000:.2f} GW, "
          f"GKM Mannheim 40% stake {coal.loc[coal.plant.str.contains('GKM'), 'coal_mw'].sum() / 1000:.2f} GW)")
    return op, mix, coal


def rwe_history(rwe):
    """RWE's wind + solar capacity and yearly additions since 2005 (back-projection of today's portfolio)."""
    built = rwe[rwe.Type.isin(RE) & rwe.Status.isin(["operating", "retired"]) & rwe["Start year"].notna()]
    years = np.arange(2005, NOW + 1)
    hist = pd.DataFrame({"year": years})
    capacity = []
    additions = []
    for y in years:
        still_running = (built["Start year"] <= y) & ~(built["Retired year"] <= y)
        capacity.append(built.loc[still_running, "mw_eq"].sum() / 1000)
        additions.append(built.loc[built["Start year"] == y, "mw_eq"].sum() / 1000)
    hist["capacity_GW"] = capacity
    hist["additions_GW"] = additions

    cap_now = hist.set_index("year").loc[NOW, "capacity_GW"]
    coverage = hist.set_index("year").loc[2024, "capacity_GW"] / RWE_REPORTED_2024     # share of RWE that GEM sees
    hist["additions_adj_GW"] = hist.additions_GW / coverage
    roll3 = hist.additions_GW.rolling(3).mean()        # average of each window of 3 consecutive years
    pace = pd.DataFrame({
        "GEM-visible": {"last 10 years": hist.additions_GW.tail(10).mean(), "last 4 years": hist.additions_GW.tail(4).mean(),
                        "best 3-year average": roll3.max()},
    })
    pace["coverage-adjusted"] = pace["GEM-visible"] / coverage
    best_end = int(hist.year[roll3.idxmax()])
    print(f"wind + solar in GEM, end {NOW}: {cap_now:.2f} GW | GEM sees {coverage:.0%} of RWE's reported 2024 capacity")
    print(f"best 3-year average in GEM: {roll3.max():.2f} GW/yr ({best_end - 2}-{best_end})")
    return built, years, hist, cap_now, coverage, pace


# ---------------------------------------------------------------------------
# RWE: pipeline checked against public evidence (hand-collected, November 2026)
# ---------------------------------------------------------------------------
def offshore_reference_class():
    """UK CfD offshore wind winners, rounds 1-6 (gov.uk allocation results; status from public sources, Nov 2026)."""
    refclass = pd.DataFrame([
        ("AR1 (2015)", "East Anglia One", 714, "operating"), ("AR1 (2015)", "Neart na Gaoithe", 448, "operating"),
        ("AR2 (2017)", "Hornsea 2", 1386, "operating"), ("AR2 (2017)", "Moray East", 950, "operating"), ("AR2 (2017)", "Triton Knoll", 860, "operating"),
        ("AR3 (2019)", "Dogger Bank A (Creyke Beck A)", 1200, "operating"), ("AR3 (2019)", "Dogger Bank B (Creyke Beck B)", 1200, "under construction"),
        ("AR3 (2019)", "Dogger Bank C (Teesside A)", 1200, "under construction"), ("AR3 (2019)", "Seagreen phase 1", 454, "operating"),
        ("AR3 (2019)", "Sofia phase 1", 1400, "under construction"),
        ("AR4 (2022)", "Hornsea 3", 2852, "under construction"), ("AR4 (2022)", "East Anglia 3 phase 1", 1372, "under construction"),
        ("AR4 (2022)", "Inch Cape phase 1", 1080, "under construction"), ("AR4 (2022)", "Moray West", 294, "operating"),
        ("AR4 (2022)", "Norfolk Boreas phase 1", 1396, "stopped (Jul 2023)"),
        ("AR6 (2024)", "Hornsea 4", 2400, "stopped (May 2025)"), ("AR6 (2024)", "East Anglia Two", 963, "under construction"),
        ("AR3 (2019)", "Forthwind (12 MW demonstrator)", 12, "no evidence of construction"),
        ("AR4 (2022)", "TwinHub (32 MW floating demonstrator)", 32, "CfD terminated"),
        ("AR6 (2024)", "Green Volt (400 MW floating)", 400, "no FID found"),
    ], columns=["round", "project", "MW", "status"])
    is_demo = refclass.project.str.contains("demonstrator|floating")
    refclass["class"] = np.where(is_demo, "demonstrator / floating", "commercial fixed-bottom")
    refclass["went ahead"] = refclass.status.isin(["operating", "under construction"])
    refclass["post-2022 round"] = refclass["round"].str.startswith(("AR4", "AR6"))
    com = refclass[refclass["class"].eq("commercial fixed-bottom")]
    p_ahead = com["went ahead"].mean()
    p_ahead_post = com.loc[com["post-2022 round"], "went ahead"].mean()
    print(f"commercial fixed-bottom, AR1-AR6: {com['went ahead'].sum()}/{len(com)} went ahead ({p_ahead:.2f}); "
          f"post-2022 rounds: {p_ahead_post:.2f}")
    return refclass, p_ahead, p_ahead_post


def offshore_evidence():
    """Our evidence on each RWE offshore project. p_main = probability in the main case, p_full = in 'Full delivery'."""
    return pd.DataFrame([
        ("Sofia wind farm", "under construction", 2026, 1.00, 0.95, 0.98, "RWE press release, 31 Aug 2026"),
        ("Thor Offshore wind farm", "under construction (RWE 51%, NBIM 49%)", 2027, 0.51, 0.95, 0.98, "RWE, 4 Jun 2025"),
        ("Nordsee 1 wind farm|Nordsee 2 wind farm", "Nordseecluster A, under construction, first power Jul 2026", 2027, 0.51, 0.95, 0.98, "RWE, 31 Aug 2026"),
        ("Nordsee 3 wind farm|Delta Nordsee wind farm", "Nordseecluster B, foundations in production, COD early 2029", 2029, 0.51, 0.85, 0.98, "RWE, 31 Aug 2026"),
        ("Oranje Offshore wind farm", "OranjeWind, under construction (RWE 50%, TotalEnergies 50%)", 2027, 0.50, 0.95, 0.98, "RWE, 31 Aug 2026"),
        ("Norfolk Vanguard wind farm", "AR7 CfD (Jan 2026); Vestas turbines contracted (Feb-Mar 2026); financial close / FID with KKR (50%) on 11 Nov 2026; offshore construction from early 2027, full commissioning of both phases expected in 2030", 2030, 0.50, 0.65, 0.95, "RWE, 14 Jan, 20 Feb, 10 Mar and 11 Nov 2026; Enerdata, 13 Nov 2026"),
        ("Dogger Bank South", "AR7 CfD, COD 2031 (West) / 2032 (East)", 2031, 0.51, 0.00, 0.00, "RWE, 14 Jan 2026"),
        ("Awel Y", "AR7 CfD, COD 2031", 2031, 0.60, 0.00, 0.00, "RWE, 14 Jan 2026"),
        ("Norfolk Boreas wind farm", "no CfD, no FID", None, 1.00, 0.00, 0.00, "no award in AR7"),
        ("Canopy Offshore|Community Offshore|New England Aqua", "US offshore activities paused (Apr 2025); Canopy ~10 years away", None, 1.00, 0.00, 0.00, "Offshore Magazine, 29 Apr 2025"),
        ("FEW Baltic II", "sold to PGE", None, 0.00, 0.00, 0.00, "Modern Power Systems / Renewable Watch, 2025-26"),
    ], columns=["pattern", "public_status", "cod", "rwe_share", "p_main", "p_full", "source"])


def build_pipeline(rwe, build_rate, evidence):
    """RWE's wind and solar projects with their probabilities of being online by 2030 in each scenario."""
    cand = rwe[rwe.Type.isin(RE) & rwe.Status.isin(PIPE_STATUS)].copy()
    cand["name"] = cand["Plant / Project name"]
    cand["gw"] = cand.mw_eq / 1000
    sy = cand["Start year"]
    base_p = cand.grp.map(build_rate) * ON_TIME
    cand["p_main"] = np.select([cand.Status.eq("construction") & ~(sy > TARGET),
                                cand.Status.eq("pre-construction") & (sy <= TARGET),
                                cand.Status.eq("announced") & (sy <= TARGET)], [P_CON, base_p, 0.5 * base_p], 0.0)
    cand["p_undated"] = np.select([cand.Status.eq("pre-construction") & sy.isna(),
                                   cand.Status.eq("announced") & sy.isna()], [base_p, 0.5 * base_p], 0.0)
    cand["p_full"] = np.select([cand.Status.eq("construction") & ~(sy > TARGET), sy <= TARGET], [0.98, 0.8], 0.0)
    cand["cod"] = sy
    cand["evidence"] = ""
    cand["source"] = "GEM status rule"

    # Offshore: 0 by default, then replaced by the evidence table
    off_mask = cand.grp.eq("offshore")
    cand.loc[off_mask, "p_main"] = 0.0
    cand.loc[off_mask, "p_undated"] = 0.0
    for _, e in evidence.iterrows():
        m = cand.name.str.contains(e.pattern) & off_mask
        if not m.any():
            print("not found in GEM:", e.pattern)
            continue
        cand.loc[m, ["p_main", "p_full", "evidence", "source"]] = [e.p_main, e.p_full, e.public_status, e.source]
        cand.loc[m, "gw"] = cand.loc[m, "Capacity (MW)"] / 1000 * e.rwe_share
        cand.loc[m, "cod"] = e.cod

    # Norfolk Vanguard is one 2.8 GW row in GEM; we split it into its West and East phases
    nv = cand.name.eq("Norfolk Vanguard wind farm")
    if nv.any():
        r = cand[nv].iloc[0]
        west, east = r.copy(), r.copy()
        west["name"], west["gw"], west["cod"] = "Norfolk Vanguard West", r.gw / 2, 2030
        east["name"], east["gw"], east["cod"] = "Norfolk Vanguard East", r.gw / 2, 2030
        cand = pd.concat([cand[~nv], pd.DataFrame([west, east])])

    cand["in_exit"] = (cand.cod <= TARGET - 1) | (cand.Status.eq("construction") & cand.cod.isna())   # online before 31 Mar 2030
    cand["de_nl"] = cand["Country/area"].isin(["Germany", "Netherlands"])
    cand["is_off_ev"] = cand.grp.eq("offshore") & cand.evidence.ne("")
    pipe = cand[(cand.p_main > 0) | (cand.p_full > 0) | (cand.p_undated > 0)].reset_index(drop=True)
    pipe["exp_gw"] = pipe.p_main * pipe.gw
    print(f"RWE wind/solar pipeline in GEM: {cand.gw.sum():.1f} GW (equity, all dates); "
          f"expected in the main case: {pipe.exp_gw.sum():.1f} GW, of which offshore "
          f"{pipe.loc[pipe.grp == 'offshore', 'exp_gw'].sum():.1f} GW")
    ev_tab = (pipe[pipe.is_off_ev].groupby(["name", "evidence", "source"])
              .agg(GW_equity=("gw", "sum"), COD=("cod", "first"), p_main=("p_main", "first")).reset_index())
    return cand, pipe, ev_tab


def pipeline_by_region(pipe, cand):
    """Expected new GW by region and technology (main case), and the undated onshore/solar GW left out."""
    region = np.where(pipe.de_nl, "Germany + Netherlands",
                      np.where(pipe["Country/area"].isin(EUROPE), "Rest of Europe", "Outside Europe"))
    comp = pipe.assign(region=region).pivot_table(index="region", columns="grp", values="exp_gw", aggfunc="sum", fill_value=0)
    comp = comp.reindex(["Germany + Netherlands", "Rest of Europe", "Outside Europe"]).fillna(0)
    comp = comp[[c for c in ["offshore", "onshore", "solar"] if c in comp]]
    undated_gw = cand.loc[cand["Start year"].isna() & ~cand.Status.eq("construction") & ~cand.grp.eq("offshore"), "gw"].sum()
    print(f"undated onshore/solar left out of the main case: {undated_gw:.1f} GW")
    return comp


def undated_check(pipe):
    """The five largest undated onshore/solar projects, checked by hand (November 2026)."""
    check = pd.DataFrame([
        ("Vientos Magallanicos wind farm", "Chile", "~1 GW wind for a green-ammonia project; environmental studies and wind measurement under way, no permit or FID found; operations expected 'at the end of 2030'", "no path to 2030 online", "Energy Magazine, 4 Jan 2024; GEM wiki"),
        ("Forged Ethic Wind Energy Project", "United States", "323 MW, Arizona; RWE page: 'in development', COD target 2024 missed; no construction start found", "possible, no date", "RWE Americas project page"),
        ("Källmyrberget wind farm", "Sweden", "permit application stage, commissioning 'not determined'", "possible, no date", "GEM wiki; Aneo project page"),
        ("Caltanissetta (RWE) solar farm", "Italy", "not named in RWE's 2026 agri-PV commissioning and construction announcements", "possible, no date", "Energy Global, 6 Jul 2026"),
        ("Hill Of Stroupster wind farm", "United Kingdom", "no RWE announcement with a date found", "possible, no date", "RWE UK press releases"),
    ], columns=["name", "country", "public status (Nov 2026)", "assessment", "source"])
    undated_gw_by_name = pipe[pipe.p_undated > 0].groupby("name").gw.sum()
    check.insert(1, "GW (equity)", check.name.map(undated_gw_by_name).round(3))
    no_path = tuple(check.loc[check.assessment.eq("no path to 2030 online"), "name"])
    return check, no_path
