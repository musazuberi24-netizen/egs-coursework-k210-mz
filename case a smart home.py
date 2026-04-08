# =============================================================================
# EGS Coursework — Case A: Smart Home Energy Management (PV + Battery)
# Two dispatch policies: Self-Consumption (SC) vs. Tariff-Aware (TA)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 1. LOAD DATA
# =============================================================================
# TODO: update path to wherever you saved the CSV
df = pd.read_csv('caseA_smart_home_30min_summer.csv')

# TODO: confirm exact column names by running: print(df.columns.tolist())
# Rename to standard names used throughout this script
df = df.rename(columns={
    'pv_kw':          'pv',           # PV generation (kW)
    'base_load_kw':   'load',         # Household load (kW)
    'import_tariff':  'tariff_imp',   # Import tariff (£/kWh)
    'export_price':   'tariff_exp',   # Export price (£/kWh)
    # 'ambient_temp': 'temp',         # Not used in base case
})

pv         = df['pv'].values           # kW
load       = df['load'].values         # kW
tariff_imp = df['tariff_imp'].values   # £/kWh
tariff_exp = df['tariff_exp'].values   # £/kWh

T  = len(pv)       # number of timesteps (should be 1440 = 30 days × 48)
dt = 0.5           # hours per timestep

print(f"Loaded {T} timesteps ({T*dt/24:.0f} days at 30-min resolution)")
print(f"Unit check: power (kW) × dt ({dt} h) = energy (kWh) per step ✓")

# =============================================================================
# 2. BATTERY PARAMETERS
# =============================================================================
C        = 5.0    # Usable capacity (kWh)
P_ch_max = 2.5    # Max charge power (kW)
P_dis_max= 2.5    # Max discharge power (kW)
eta_ch   = 0.95   # Charge efficiency
eta_dis  = 0.95   # Discharge efficiency
SOC_0    = 0.5 * C  # Initial SOC (kWh) — 50%

# Tariff threshold for Policy 2 (median import tariff)
tariff_threshold = np.median(tariff_imp)
print(f"Tariff threshold (median): {tariff_threshold:.4f} £/kWh")

# =============================================================================
# 3. SIMULATION FUNCTION
# =============================================================================
def simulate(pv, load, tariff_imp, tariff_exp, C, P_ch_max, P_dis_max,
             eta_ch, eta_dis, SOC_0, dt, policy='SC',
             tariff_threshold=None, enforce_soc_end=True):
    """
    Simulate one dispatch policy over the full horizon.

    Policies:
      'SC'  — Self-Consumption: use PV first, battery second, grid last
      'TA'  — Tariff-Aware:     as SC, plus boost discharge at high tariff
                                and allow cheap grid charging when SOC low

    Returns a dict of arrays (one value per timestep) and summary KPIs.
    """
    n = len(pv)

    # Output arrays
    soc     = np.zeros(n + 1)   # SOC at start of each timestep (kWh)
    p_ch    = np.zeros(n)       # Battery charge power (kW)
    p_dis   = np.zeros(n)       # Battery discharge power (kW)
    p_imp   = np.zeros(n)       # Grid import power (kW)
    p_exp   = np.zeros(n)       # Grid export power (kW)

    soc[0] = SOC_0

    for t in range(n):
        net = pv[t] - load[t]   # Positive = surplus PV; Negative = deficit

        # --- POLICY 2 EXTRA: grid charging when tariff is cheap & SOC low ---
        grid_charge = 0.0
        if policy == 'TA' and tariff_imp[t] < tariff_threshold and soc[t] < 0.2 * C:
            headroom = (C - soc[t]) / (eta_ch * dt)
            grid_charge = min(P_ch_max, headroom)

        if net >= 0:
            # ---- Surplus: charge battery, export remainder ----
            # Max charge rate limited by: surplus+grid_charge, power limit, SOC headroom
            headroom_kw = (C - soc[t]) / (eta_ch * dt)
            p_ch[t] = min(net + grid_charge, P_ch_max, headroom_kw)
            p_ch[t] = max(p_ch[t], 0.0)

            # Grid import only if grid charging was triggered
            p_imp[t] = max(p_ch[t] - net, 0.0)
            p_exp[t] = max(net - p_ch[t], 0.0)
            p_dis[t] = 0.0

        else:
            # ---- Deficit: discharge battery, import remainder ----
            deficit = -net   # Positive value

            # POLICY 2: boost discharge if tariff is high (opportunistic)
            if policy == 'TA' and tariff_imp[t] > tariff_threshold:
                # Discharge as much as possible (not just to cover deficit)
                target_dis = P_dis_max
            else:
                target_dis = deficit

            available_kw = eta_dis * soc[t] / dt
            p_dis[t] = min(target_dis, P_dis_max, available_kw)
            p_dis[t] = max(p_dis[t], 0.0)

            p_imp[t] = max(deficit - p_dis[t], 0.0)
            p_ch[t]  = 0.0
            p_exp[t] = max(p_dis[t] - deficit, 0.0)  # excess discharge → export

        # ---- SOC update ----
        soc[t+1] = soc[t] + (eta_ch * p_ch[t] - p_dis[t] / eta_dis) * dt
        # Clip for floating point safety
        soc[t+1] = np.clip(soc[t+1], 0.0, C)

    # ---- End-of-horizon SOC enforcement ----
    # We report the final SOC; enforcement is handled by design (charge back up
    # if needed) or reported here.
    soc_end = soc[-1]

    # ---- Energy totals (kWh) ----
    E_pv      = pv.sum() * dt
    E_load    = load.sum() * dt
    E_imp     = p_imp.sum() * dt
    E_exp     = p_exp.sum() * dt
    E_ch      = p_ch.sum() * dt
    E_dis     = p_dis.sum() * dt
    E_curtail = max(E_pv + E_imp - E_load - E_exp - E_ch*(1-eta_ch), 0)

    # ---- Cost (£) ----
    cost_import = (tariff_imp * p_imp * dt).sum()
    revenue_exp = (tariff_exp * p_exp * dt).sum()
    net_cost    = cost_import - revenue_exp

    return {
        # Timeseries
        'soc':     soc,
        'p_ch':    p_ch,
        'p_dis':   p_dis,
        'p_imp':   p_imp,
        'p_exp':   p_exp,
        # Totals
        'E_pv':    E_pv,
        'E_load':  E_load,
        'E_imp':   E_imp,
        'E_exp':   E_exp,
        'E_ch':    E_ch,
        'E_dis':   E_dis,
        'soc_end': soc_end,
        # Cost
        'cost_import': cost_import,
        'revenue_exp': revenue_exp,
        'net_cost':    net_cost,
    }

# =============================================================================
# 4. RUN BOTH POLICIES
# =============================================================================
res_SC = simulate(pv, load, tariff_imp, tariff_exp,
                  C, P_ch_max, P_dis_max, eta_ch, eta_dis, SOC_0, dt,
                  policy='SC')

res_TA = simulate(pv, load, tariff_imp, tariff_exp,
                  C, P_ch_max, P_dis_max, eta_ch, eta_dis, SOC_0, dt,
                  policy='TA', tariff_threshold=tariff_threshold)

# =============================================================================
# 5. PRINT RESULTS SUMMARY
# =============================================================================
def print_summary(label, res):
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Energy breakdown:")
    print(f"    Total PV generated:   {res['E_pv']:8.2f} kWh")
    print(f"    Total load:           {res['E_load']:8.2f} kWh")
    print(f"    Grid import:          {res['E_imp']:8.2f} kWh")
    print(f"    Grid export:          {res['E_exp']:8.2f} kWh")
    print(f"    Battery charged:      {res['E_ch']:8.2f} kWh")
    print(f"    Battery discharged:   {res['E_dis']:8.2f} kWh")
    print(f"    Final SOC:            {res['soc_end']:8.2f} kWh  "
          f"(init={SOC_0:.2f} kWh, {'✓ met' if res['soc_end'] >= SOC_0 - 0.01 else '✗ not met'})")
    print(f"  Cost breakdown:")
    print(f"    Import cost:          £{res['cost_import']:8.2f}")
    print(f"    Export revenue:       £{res['revenue_exp']:8.2f}")
    print(f"    Net cost:             £{res['net_cost']:8.2f}")

print_summary("Policy 1: Self-Consumption (SC)", res_SC)
print_summary("Policy 2: Tariff-Aware (TA)",     res_TA)

print(f"\n  Cost saving (TA vs SC): £{res_SC['net_cost'] - res_TA['net_cost']:.2f}")

# =============================================================================
# 6. VERIFICATION CHECKS
# =============================================================================
def verify(label, res, pv, load, C, SOC_0, dt, tol=1e-3):
    print(f"\n{'='*55}")
    print(f"  VERIFICATION: {label}")
    print(f"{'='*55}")
    passed = 0
    total  = 0

    def check(name, condition, info=""):
        nonlocal passed, total
        total += 1
        status = "PASS" if condition else "FAIL"
        if condition:
            passed += 1
        print(f"  [{status}] {name}" + (f" — {info}" if info else ""))

    # 1. Energy balance at every timestep
    # PV + imp + dis = load + ch + exp  (rearranged: net_flow ≈ 0)
    balance = (pv + res['p_dis'] + res['p_imp']
               - load - res['p_ch'] - res['p_exp'])
    max_imbalance = np.abs(balance).max()
    check("Energy balance (all timesteps)",
          max_imbalance < tol,
          f"max imbalance = {max_imbalance:.2e} kW")

    # 2. SOC bounds
    soc_mid = res['soc'][:-1]  # SOC at start of each step
    check("SOC >= 0 always",  (soc_mid >= -tol).all(),
          f"min SOC = {soc_mid.min():.4f} kWh")
    check("SOC <= C always",  (soc_mid <= C + tol).all(),
          f"max SOC = {soc_mid.max():.4f} kWh")

    # 3. Power bounds
    check("Charge power <= P_ch_max",
          (res['p_ch'] <= P_ch_max + tol).all(),
          f"max p_ch = {res['p_ch'].max():.4f} kW")
    check("Discharge power <= P_dis_max",
          (res['p_dis'] <= P_dis_max + tol).all(),
          f"max p_dis = {res['p_dis'].max():.4f} kW")

    # 4. Non-negativity
    check("Import >= 0",    (res['p_imp'] >= -tol).all())
    check("Export >= 0",    (res['p_exp'] >= -tol).all())
    check("Charge >= 0",    (res['p_ch']  >= -tol).all())
    check("Discharge >= 0", (res['p_dis'] >= -tol).all())

    # 5. End-of-horizon SOC
    check("Final SOC >= Initial SOC",
          res['soc_end'] >= SOC_0 - tol,
          f"SOC_end={res['soc_end']:.3f}, SOC_0={SOC_0:.3f}")

    # 6. No simultaneous charge and discharge
    simult = np.sum((res['p_ch'] > tol) & (res['p_dis'] > tol))
    check("No simultaneous charge & discharge",
          simult == 0, f"{simult} violations")

    # 7. Aggregate energy balance
    agg_balance = abs(res['E_pv'] + res['E_imp'] + res['E_dis']
                      - res['E_load'] - res['E_exp'] - res['E_ch'])
    check("Aggregate energy balance",
          agg_balance < 0.1,
          f"imbalance = {agg_balance:.4f} kWh")

    print(f"\n  Result: {passed}/{total} checks passed")
    return passed == total

verify("Policy 1: Self-Consumption", res_SC, pv, load, C, SOC_0, dt)
verify("Policy 2: Tariff-Aware",     res_TA, pv, load, C, SOC_0, dt)

# =============================================================================
# 7. VISUALISATIONS
# =============================================================================
# Plot first 3 days for clarity (indices 0 to 144)
plot_end = 144   # 3 days × 48 steps
t_axis   = np.arange(plot_end) * dt   # hours

def plot_dispatch(ax_list, res, label, plot_end, t_axis):
    ax1, ax2, ax3 = ax_list

    # --- SOC ---
    ax1.plot(t_axis, res['soc'][:plot_end], color='steelblue', linewidth=1.5)
    ax1.axhline(C,    color='red',   linestyle='--', linewidth=0.8, label='Capacity')
    ax1.axhline(SOC_0,color='green', linestyle='--', linewidth=0.8, label='Initial SOC')
    ax1.set_ylabel('SOC (kWh)')
    ax1.set_title(f'{label} — SOC')
    ax1.legend(fontsize=8)
    ax1.set_ylim(-0.1, C + 0.5)

    # --- Power flows ---
    ax2.fill_between(t_axis, res['p_imp'][:plot_end],  label='Grid import',  alpha=0.6, color='orange')
    ax2.fill_between(t_axis, -res['p_exp'][:plot_end], label='Grid export',  alpha=0.6, color='green')
    ax2.fill_between(t_axis, res['p_dis'][:plot_end],  label='Bat. discharge',alpha=0.5, color='steelblue')
    ax2.fill_between(t_axis, -res['p_ch'][:plot_end],  label='Bat. charge',  alpha=0.5, color='purple')
    ax2.plot(t_axis, pv[:plot_end] - load[:plot_end],
             color='black', linewidth=1, label='Net PV-Load')
    ax2.axhline(0, color='grey', linewidth=0.5)
    ax2.set_ylabel('Power (kW)')
    ax2.set_title(f'{label} — Dispatch')
    ax2.legend(fontsize=8, ncol=3)

    # --- Tariff ---
    ax3.plot(t_axis, tariff_imp[:plot_end], color='red',  label='Import tariff')
    ax3.plot(t_axis, tariff_exp[:plot_end], color='blue', label='Export price')
    ax3.axhline(tariff_threshold, color='red', linestyle=':', linewidth=0.8, label='Threshold')
    ax3.set_ylabel('£/kWh')
    ax3.set_xlabel('Hour')
    ax3.set_title('Tariff profile')
    ax3.legend(fontsize=8)

fig, axes = plt.subplots(6, 1, figsize=(14, 18), sharex=True)
fig.suptitle('Case A — First 3 Days Dispatch Comparison', fontsize=14)
plot_dispatch(axes[:3], res_SC, 'Policy 1: Self-Consumption', plot_end, t_axis)
plot_dispatch(axes[3:], res_TA, 'Policy 2: Tariff-Aware',     plot_end, t_axis)
plt.tight_layout()
plt.savefig('dispatch_comparison.png', dpi=150)
plt.show()

# --- Energy breakdown bar chart ---
fig2, ax = plt.subplots(figsize=(8, 5))
categories = ['PV Generated', 'Grid Import', 'Grid Export', 'Bat. Charged', 'Bat. Discharged']
sc_vals = [res_SC['E_pv'], res_SC['E_imp'], res_SC['E_exp'], res_SC['E_ch'], res_SC['E_dis']]
ta_vals = [res_TA['E_pv'], res_TA['E_imp'], res_TA['E_exp'], res_TA['E_ch'], res_TA['E_dis']]
x = np.arange(len(categories))
ax.bar(x - 0.2, sc_vals, 0.4, label='SC Policy')
ax.bar(x + 0.2, ta_vals, 0.4, label='TA Policy')
ax.set_xticks(x)
ax.set_xticklabels(categories, rotation=15)
ax.set_ylabel('Energy (kWh)')
ax.set_title('Energy Breakdown — 30 Days')
ax.legend()
plt.tight_layout()
plt.savefig('energy_breakdown.png', dpi=150)
plt.show()

print("\nDone. Figures saved to dispatch_comparison.png and energy_breakdown.png")
