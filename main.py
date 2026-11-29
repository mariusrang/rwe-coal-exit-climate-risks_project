"""
main.py
Runs the whole analysis from the raw GEM file to the tables in results/ and the figures in figures/.

    python main.py

The steps follow the structure of the paper: the European sector, then RWE (audit, calibration, pipeline,
replacement ratio, scenarios, criteria, benchmarks, sensitivities), then the extensions.
"""
import json
import warnings

import numpy as np
import pandas as pd

from src.config import OUT, TARGET, NOW, N, H_YEAR, CF_RANGE, CF_MODE, EF, ON_TIME, P_CON, RHO, PRICES, CREDIT, \
    RWE_REPORTED_2024, INT_2022, EBITDA_2025, EBITDA_2027, NECP_MULT, OTHER_RE_TWH
from src import data_processing as dp
from src import model as md
from src import visualization as vz

warnings.filterwarnings("ignore")


def main():
    OUT.mkdir(exist_ok=True)
    vz.setup_style()

    # -----------------------------------------------------------------------
    # 1. Data
    # -----------------------------------------------------------------------
    print("\n=== 1. Loading and cleaning the data")
    gipt = dp.load_gem()
    eu = dp.europe(gipt)
    build_rate = dp.build_rates(gipt)               # sector build rates, measured on the whole GEM database
    print("GEM-wide build rates (MW-weighted):", {k: round(v, 2) for k, v in build_rate.items()})
    coal_eu = dp.europe_coal(eu)

    # -----------------------------------------------------------------------
    # 2. Sector view: Europe's coal exit
    # -----------------------------------------------------------------------
    print("\n=== 2. Sector view")
    by_country = md.coal_by_country(coal_eu)
    years_s, left_eu, left_de = md.retirement_schedule(coal_eu)
    plants = md.carbon_exposure(coal_eu)
    stranded = md.break_even_prices(coal_eu)
    ctry, eu_ratio = md.country_gap(eu, coal_eu, build_rate)
    peers = md.peer_table(gipt, eu, build_rate)
    vz.plot_coal_by_country(by_country)
    vz.plot_coal_schedule(years_s, left_eu, left_de)
    vz.plot_stranded_assets(plants)
    vz.plot_country_gap(ctry)
    vz.plot_peers(peers)

    # -----------------------------------------------------------------------
    # 3. RWE: audit, portfolio, history, calibration, coal to replace
    # -----------------------------------------------------------------------
    print("\n=== 3. RWE: data audit, portfolio and calibration")
    rwe, audit, audit_table = dp.rwe_units(gipt)
    op, mix, coal = dp.rwe_portfolio(rwe)
    built, years, hist, cap_now, coverage, pace = dp.rwe_history(rwe)
    cal = md.calibrate(rwe)
    B, B_DRAW = cal["B"], cal["B_DRAW"]
    coal_cf_eff = CF_MODE["coal"] * B
    coal_gw_main, coal_gw_noeems, coal_gw_nogkm, coal_twh = md.coal_to_replace(coal, coal_cf_eff)
    vz.plot_portfolio_coal_timeline(mix, coal)
    vz.plot_history(hist)

    # -----------------------------------------------------------------------
    # 4. RWE: pipeline, expected replacement ratio and bridge from Lab 5
    # -----------------------------------------------------------------------
    print("\n=== 4. RWE: pipeline and replacement ratio")
    refclass, p_ahead, _ = dp.offshore_reference_class()
    cand, pipe, ev_tab = dp.build_pipeline(rwe, build_rate, dp.offshore_evidence())
    comp = dp.pipeline_by_region(pipe, cand)
    undated, undated_no_path = dp.undated_check(pipe)
    vz.plot_pipeline_composition(comp)

    pipe_cf = np.average(pipe.grp.map(CF_MODE), weights=pipe.exp_gw)       # average capacity factor of the expected pipeline
    adj = np.where(pipe.grp.ne("offshore"), 1 / coverage, 1.0)              # coverage-adjusted basis: onshore/solar only
    metric = md.metric_table(pipe, adj, coal_twh)
    print(metric.round(2).to_string())
    bridge = md.bridge_table(rwe, pipe, adj, build_rate, coal_gw_main, coal_gw_noeems, coal_cf_eff, coal_twh)

    # -----------------------------------------------------------------------
    # 5. Monte Carlo scenarios and criteria
    # -----------------------------------------------------------------------
    print("\n=== 5. Monte Carlo scenarios and criteria C1 / C2")
    mc = md.MonteCarlo(pipe, adj, build_rate, coal_gw_main, B_DRAW)
    scen, SCEN, ratio_draws, newgw_draws, P_MAIN, P_FULL, boot_idx, last10 = md.run_scenarios(mc, hist, coverage)
    print(scen[["ratio_median", "ratio_p05", "ratio_p95", "P(ratio>=1)"]].round(2).to_string())
    need_new_gw = coal_twh / (pipe_cf * H_YEAR)
    vz.plot_scenarios(newgw_draws, ratio_draws, need_new_gw, md.r05)

    req, hist_pace, add_ex, cov_star, cov_grid = md.criterion_c2(pace, built, years, coverage, need_new_gw)
    guid_pace, guid_ratio = md.guidance(pipe_cf, coal_twh)
    c1, r_exit = md.criterion_c1(mc, scen, P_MAIN)

    # -----------------------------------------------------------------------
    # 6. Benchmarks, verdict triggers, sensitivities, back-test
    # -----------------------------------------------------------------------
    print("\n=== 6. Benchmarks and robustness")
    iea, iea_mult, cap22, old = md.iea_benchmark(hist, built, cap_now, coverage, newgw_draws)
    necp = md.necp_benchmark(mc, built, P_MAIN, P_FULL)
    flip, x_c1, x_med = md.verdict_triggers(mc, SCEN, ratio_draws, guid_ratio, need_new_gw)   # must run before the sensitivities
    sens = md.sensitivities(mc, eu, cand, op, ratio_draws, P_MAIN, r_exit, undated_no_path, B, cal["B_GEN"], B_DRAW,
                            coal_gw_main, coal_gw_noeems, coal_gw_nogkm, coal_twh, build_rate)
    track_var = md.track_record_variants(mc, hist, add_ex, boot_idx, coverage)
    roll = md.backtest(hist)
    vz.plot_tornado(sens)

    # -----------------------------------------------------------------------
    # 7. Extensions: SBTi intensity and emission gap, carbon costs, firm capacity, levers
    # -----------------------------------------------------------------------
    print("\n=== 7. Extensions")
    f30 = md.Fossil2030(rwe, op, coal, built, hist, cap_now, old, B, B_DRAW, cal["modelled"])
    gap = md.intensity_gap(f30, SCEN)
    model_free = md.sbti_model_free(f30.int_target)
    em_paths = md.emission_paths(f30, B)
    anchor = cal["reported"][2025] / cal["calib"].loc[2025, "fitted_Mt"]
    var_tab = md.carbon_cost_ratio(gap, cal["reported"])
    bill, bill_total = md.carbon_bill(em_paths, anchor)
    firm = md.firm_capacity(pipe, coal_gw_main, f30.new_gas_gw)
    levers, gas_cf_needed = md.decarbonization_levers(f30, mc, SCEN, x_c1)
    vz.plot_emissions_intensity(cal["reported"], cal["calib"], em_paths, anchor, gap, f30.int_target, INT_2022)
    vz.plot_carbon_cost_ratio(var_tab)
    vz.plot_carbon_bill(bill)
    vz.plot_levers(levers, f30.int_target)
    vz.plot_slides(ratio_draws, ctry, gap, f30.int_target)

    # -----------------------------------------------------------------------
    # 8. Export
    # -----------------------------------------------------------------------
    print("\n=== 8. Saving the results")
    pipe_out = pipe[["name", "Country/area", "grp", "Status", "cod", "gw", "p_main", "p_full", "p_undated", "is_off_ev",
                     "in_exit", "de_nl", "evidence", "source"]].rename(columns={"Country/area": "country", "grp": "tech", "Status": "status"})
    pipe_out["is_con"] = pipe_out.status.eq("construction") & ~pipe_out.is_off_ev
    tables = {
        "rwe_pipeline_units.csv": (pipe_out, False),
        "rwe_coal_units.csv": (coal[["label", "kind", "Capacity (MW)", "w", "coal_mw", "Start year", "Retired year",
                                     "close_contract", "close_reserve", "is_reserve_unit", "corrected"]], False),
        "rwe_history.csv": (hist, False), "scenario_summary.csv": (scen.reset_index(), False),
        "sensitivities.csv": (sens, True), "europe_country_gap.csv": (ctry, False), "peers_europe.csv": (peers, False),
        "europe_coal_plants_exposure.csv": (plants, False), "intensity_gap.csv": (gap, False),
        "emission_paths.csv": (em_paths, False), "emissions_calibration.csv": (cal["calib"], True),
        "carbon_cost_ratio.csv": (var_tab, True), "offshore_evidence.csv": (ev_tab, False),
        "criterion_c2.csv": (hist_pace, True), "criterion_c1.csv": (c1, True),
        "iea_benchmark.csv": (iea.reset_index(), False), "metric_perimeters.csv": (metric, True),
        "bridge.csv": (bridge, False), "calibration_out_of_sample.csv": (cal["oos"], True),
        "c2_coverage_range.csv": (cov_grid, False), "necp_benchmark.csv": (necp.reset_index(), False),
        "verdict_triggers.csv": (flip, True), "track_record_variants.csv": (track_var.reset_index(), False),
        "sbti_model_free.csv": (model_free, True), "offshore_reference_class.csv": (refclass, False),
        "undated_projects_checked.csv": (undated, False), "rwe_data_audit.csv": (audit_table, False),
        "europe_coal_stranded_by_margin.csv": (stranded, True), "carbon_bill_2026_2030.csv": (bill, False),
        "carbon_bill_cumulative.csv": (bill_total, True), "decarbonization_levers.csv": (levers, True),
        "backtest_interval_coverage.csv": (roll, True),
    }
    for name, (table, keep_index) in tables.items():
        table.to_csv(OUT / name, index=keep_index)

    params = {
        "source": "GEM Global Integrated Power Tracker, September 2026 V2 (CC BY 4.0)",
        "target": TARGET, "now": NOW, "N": N, "H_YEAR": H_YEAR, "cf_range": CF_RANGE, "cf_mode": CF_MODE, "ef": EF,
        "B": B, "B_SE": cal["B_SE"], "coal_cf_eff": coal_cf_eff, "build_rate": build_rate, "on_time": ON_TIME, "p_con": P_CON, "rho": RHO,
        "cap_now": cap_now, "old_retiring": old, "coverage": coverage, "reported_2024": RWE_REPORTED_2024,
        "coal_gw_main": coal_gw_main, "coal_gw_noeems": coal_gw_noeems, "coal_gw_nogkm": coal_gw_nogkm, "coal_twh": coal_twh,
        "gas_gw": f30.gas_gw_now, "new_gas_gw": f30.new_gas_gw, "need_new_gw": need_new_gw, "req_pace": req,
        "pace": pace.to_dict(), "hist_additions_last10": last10.tolist(), "pipe_cf": pipe_cf,
        "int_2022": INT_2022, "int_target": f30.int_target, "ebitda_2025": EBITDA_2025, "ebitda_2027": EBITDA_2027,
        "prices": PRICES, "credit": CREDIT, "firm": firm.to_dict(), "eu_ratio": eu_ratio,
        "metric": metric.to_dict(), "iea_mult": iea_mult, "cap22": cap22,
        "scenarios": scen.reset_index().to_dict(orient="records"),
        "c1": c1.reset_index().to_dict(orient="records"), "c2": hist_pace.reset_index().to_dict(orient="records"),
        "b_gen": cal["B_GEN"], "p_ahead_cfd": p_ahead, "b_train": cal["B_TRAIN"], "cov_star": cov_star, "x_c1": x_c1, "x_med": x_med,
        "necp_mult": NECP_MULT, "anchor_2025": anchor,
        "mix_now": mix.to_dict(), "guidance_pace": guid_pace, "guidance_ratio": guid_ratio,
        "existing_re_2030_twh": f30.existing_re_2030, "other_re_twh": OTHER_RE_TWH,
        "gas_cf_needed_for_sbti": gas_cf_needed,
    }
    (OUT / "params.json").write_text(json.dumps(params, indent=1, default=float))
    print(f"saved {len(tables) + 1} files in results/ and the figures in figures/")

    # -----------------------------------------------------------------------
    # Headline results
    # -----------------------------------------------------------------------
    cp = scen.loc[("Current plan", "GEM")]
    print("\n=== Headline results")
    print(f"coal output to replace:            {coal_twh:.1f} TWh/yr ({coal_gw_main:.1f} GW)")
    print(f"replacement ratio 2030 (Current):  {cp.ratio_median:.2f} [{cp.ratio_p05:.2f}-{cp.ratio_p95:.2f}], "
          f"P(ratio >= 1) = {cp['P(ratio>=1)']:.2f} -> C1 {'met' if cp['P(ratio>=1)'] >= 0.66 else 'not met'}")
    ratio_c2 = hist_pace.loc["coverage-adjusted", "required / best (end of 2030 (5 years))"]
    print(f"pace needed / best 3-year pace:    {ratio_c2:.2f} -> C2 {'met' if ratio_c2 <= 1 else 'not met'}")
    print(f"extra dated GW needed for C1:      {x_c1:.1f} GW")
    print(f"2030 intensity vs SBTi target:     {gap.loc[3, 'intensity_t_MWh']:.3f} vs {f30.int_target:.3f} t/MWh "
          f"(emission gap {gap.loc[3, 'emission_gap_Mt']:.1f} Mt)")


if __name__ == "__main__":
    main()
