### Simulate the operation process
import numpy as np
import gurobipy as gp
from gurobipy import GRB

from utils.distribution import Gen_Quantile
from utils.case import Case

class Dispatch(object):
    """
    Dispatch class for operation optimization
    """
    def __init__(self, param_fixed, param_adjustable, param_predicted, file_probability='data/processed/worst_rates.csv', b_robust=False):
        """
        Initiation
        """
        # Parameters
        self.param_fixed = param_fixed
        self.param_adjustable = param_adjustable
        self.param_predicted = param_predicted

        self.gen_quantile = Gen_Quantile(file_probability=file_probability, b_robust=b_robust)

        # States
        param_changing = {}
        param_changing['soh_battery'] = np.ones((len(self.param_fixed['mpc']['pack']), self.param_fixed['Num_Series']))
        self.param_changing = param_changing
        self.update_soh()

        self.model_init()

    def update_soh(self):
        """
        battery SOH -> pack SOH -> ESS SOH
        - pack SOH: min over series batteries
        - ESS SOH: mean over packs
        """
        soh_battery = np.asarray(self.param_changing['soh_battery'], dtype=float)  # (nPack, Num_Series)

        # pack SOH: min in series
        self.param_changing['soh_pack'] = np.min(soh_battery, axis=1)  # (nPack,)

        # ESS SOH: mean of packs that belong to that ESS
        mpc = self.param_fixed['mpc']
        ess_bus = mpc['ess'][:, 0].astype(int)  # 1-based bus index
        pack_bus = mpc['pack'].astype(int)      # length nPack, each is 1-based bus index

        nESS = ess_bus.size
        soh_ess = np.zeros((nESS,), dtype=float)
        for i in range(nESS):
            mask = (pack_bus == ess_bus[i])
            if np.any(mask):
                soh_ess[i] = float(np.mean(self.param_changing['soh_pack'][mask]))
            else:
                raise ValueError(
                    f"ESS {i} does not have packs"
                )

        self.param_changing['soh_ess'] = soh_ess

    def model_init(self):
        """
        Real-time optimization model initiation

        - LinDistFlow (radial network) constraints:
            * Nodal active/reactive balance
            * Voltage drop equations
            * Line apparent power limits
            * Voltage magnitude limits
        - DER constraints:
            * Generator limits
            * ESS charge/discharge dynamics & bounds (with SOH-dependent usable range)
        - Grid interaction:
            * Import/export split: p0 = p_B - p_S

        Notes
        -----
        This function builds the structure of the optimization model.
        The time-series RHS terms (loads/renewables, initial ESS energy, prices, etc.)
        can be updated later by modifying constraint RHS / objective coefficients.
        """
        # -----------------------------
        # Settings / parameters
        # -----------------------------
        if hasattr(self, "model"): 
            self.model.dispose()

        Num_T = int(self.param_fixed['Num_T'])
        Tau = float(np.asarray(self.param_fixed['Tau']).ravel()[0])

        # TOU prices (buy/sell)
        Lambda_B = np.asarray(self.param_fixed['Lambda_B'], dtype=float).ravel()
        Lambda_S = np.asarray(self.param_fixed['Lambda_S'], dtype=float).ravel()
        if Lambda_B.size != Num_T or Lambda_S.size != Num_T:
            raise ValueError("Lambda_B / Lambda_S length must equal Num_T")

        mpc = self.param_fixed['mpc']
        baseMVA = float(mpc['baseMVA'])

        # -----------------------------
        # Changing parameters (ESS health, usable energy range)
        # [E_L, E_H] shrinks with SOH
        # -----------------------------
        soh_ess = np.asarray(self.param_changing['soh_ess'], dtype=float).ravel()  # (nESS,)
        ess_bus = mpc['ess'][:, 0].astype(int) - 1                                # 0-based bus indices
        packs = mpc['ess'][:, 1].astype(float)                                    # (nESS,)
        Num_Series = float(self.param_fixed['Num_Series'])

        nESS = int(ess_bus.size)

        # Nominal energy capacity C_i (p.u.) at SOH=1
        C_nom = packs * Num_Series * float(self.param_fixed['Init_E_H']) / baseMVA / 1e6  # (nESS,)

        # SOH-dependent usable bounds
        E_L = 0.5 * C_nom * (1.0 - soh_ess)
        E_H = 0.5 * C_nom * (1.0 + soh_ess)

        # Initial energy (will typically be updated online by MPC)
        # Here we initialize at the user-provided fraction of nominal.
        E_0 = (E_L + E_H) / 2

        Eta_C = float(self.param_fixed['Init_Eta_C'])
        Eta_D = float(self.param_fixed['Init_Eta_D'])

        P_CH = packs * Num_Series * float(self.param_fixed['Init_P_CH']) / baseMVA / 1e6  # (nESS,)
        P_DH = packs * Num_Series * float(self.param_fixed['Init_P_DH']) / baseMVA / 1e6  # (nESS,)

        # -----------------------------
        # Adjustable parameters (degradation penalty θ)
        # θ_i = λ * h_i + π
        # -----------------------------
        param_lambda = np.asarray(self.param_adjustable['lambda'], dtype=float).ravel()
        param_pi = np.asarray(self.param_adjustable['pi'], dtype=float).ravel()

        Theta = soh_ess * param_lambda + param_pi  # (nESS,)

        # Normalizer in degradation term
        E_norm = np.maximum(C_nom, 1e-9)

        # -----------------------------
        # Build a blank network snapshot (RHS will be updated online)
        # -----------------------------
        daily_load_curve = np.zeros((Num_T,), dtype=float)
        daily_renew_curve = np.zeros((Num_T,), dtype=float)

        (ntime, nbus, vref, vref_idx, vmax, vmin,
            p_load, q_load, p_renew,
            nline, R, X, S, ifrom, ito, fbus, tbus,
            ess_bus, nESS, iess,
            ngen, qgmax, qgmin, pgmax, pgmin, cgen, co2gen, igen) = Case.processcase(
            mpc, daily_load_curve, daily_renew_curve
        )
        assert ntime == Num_T, "processcase() time length mismatch"

        # Conservative physical bounds used to improve numeric robustness.
        # Load/renew multipliers are clipped to [0, 1] in Case.Num_T_24().
        load_mult_max = float(np.max(np.asarray(self.param_predicted['P_L_set'], dtype=float)))
        renew_mult_max = float(np.max(np.asarray(self.param_predicted['P_R_set'], dtype=float)))
        bus_pd_pu = np.asarray(mpc['bus'][:, 2], dtype=float) / baseMVA
        bus_qd_pu = np.asarray(mpc['bus'][:, 3], dtype=float) / baseMVA
        total_p_load_max = float(np.sum(bus_pd_pu) * load_mult_max)
        total_q_load_max = float(np.sum(bus_qd_pu) * load_mult_max)
        total_p_renew_max = float(np.sum(np.asarray(mpc.get('renew', np.zeros((0, 2))), dtype=float)[:, 1]) / baseMVA * renew_mult_max)
        total_pg_max = float(np.sum(np.asarray(pgmax, dtype=float))) if ngen > 0 else 0.0
        total_qg_cap = float(np.sum(np.maximum(np.abs(np.asarray(qgmin, dtype=float)), np.abs(np.asarray(qgmax, dtype=float))))) if ngen > 0 else 0.0
        total_pch_max = float(np.sum(np.asarray(P_CH, dtype=float)))
        total_pdh_max = float(np.sum(np.asarray(P_DH, dtype=float)))

        p0_import_max = total_p_load_max + total_pch_max
        p0_export_max = total_p_renew_max + total_pg_max + total_pdh_max
        q0_abs_max = total_q_load_max + total_qg_cap

        v_lb = np.repeat((np.asarray(vmin, dtype=float) ** 2).reshape(-1, 1), Num_T, axis=1)
        v_ub = np.repeat((np.asarray(vmax, dtype=float) ** 2).reshape(-1, 1), Num_T, axis=1)
        s_abs = np.asarray(S, dtype=float).reshape(-1, 1)
        p_line_lb = np.repeat(-s_abs, Num_T, axis=1)
        p_line_ub = np.repeat(s_abs, Num_T, axis=1)
        q_line_lb = np.repeat(-s_abs, Num_T, axis=1)
        q_line_ub = np.repeat(s_abs, Num_T, axis=1)
        e_lb = np.repeat(np.asarray(E_L, dtype=float).reshape(-1, 1), Num_T, axis=1)
        e_ub = np.repeat(np.asarray(E_H, dtype=float).reshape(-1, 1), Num_T, axis=1)
        pg_lb = np.repeat(np.asarray(pgmin, dtype=float).reshape(-1, 1), Num_T, axis=1) if ngen > 0 else np.zeros((0, Num_T))
        pg_ub = np.repeat(np.asarray(pgmax, dtype=float).reshape(-1, 1), Num_T, axis=1) if ngen > 0 else np.zeros((0, Num_T))
        qg_lb = np.repeat(np.asarray(qgmin, dtype=float).reshape(-1, 1), Num_T, axis=1) if ngen > 0 else np.zeros((0, Num_T))
        qg_ub = np.repeat(np.asarray(qgmax, dtype=float).reshape(-1, 1), Num_T, axis=1) if ngen > 0 else np.zeros((0, Num_T))

        # -----------------------------
        # Build Gurobi model
        # -----------------------------
        model = gp.Model("dispatch_linDistFlow")
        model.setParam('OutputFlag', 0)

        # Grid import/export
        p_B = model.addMVar((Num_T,), lb=0.0, vtype=GRB.CONTINUOUS, name='p_B')
        p_S = model.addMVar((Num_T,), lb=0.0, vtype=GRB.CONTINUOUS, name='p_S')
        p0 = model.addMVar((Num_T,), lb=-p0_export_max, ub=p0_import_max, vtype=GRB.CONTINUOUS, name='p0')
        q0 = model.addMVar((Num_T,), lb=-q0_abs_max, ub=q0_abs_max, vtype=GRB.CONTINUOUS, name='q0')

        # Network variables (LinDistFlow)
        v = model.addMVar((nbus, Num_T), lb=v_lb, ub=v_ub, vtype=GRB.CONTINUOUS, name='v')   # squared voltage
        p = model.addMVar((nline, Num_T), lb=p_line_lb, ub=p_line_ub, vtype=GRB.CONTINUOUS, name='p')  # line P
        q = model.addMVar((nline, Num_T), lb=q_line_lb, ub=q_line_ub, vtype=GRB.CONTINUOUS, name='q')  # line Q

        # Generators
        pg = model.addMVar((ngen, Num_T), lb=pg_lb, ub=pg_ub, vtype=GRB.CONTINUOUS, name='pg')
        qg = model.addMVar((ngen, Num_T), lb=qg_lb, ub=qg_ub, vtype=GRB.CONTINUOUS, name='qg')

        # ESS (charge/discharge split)
        p_C = model.addMVar((nESS, Num_T), lb=0.0, vtype=GRB.CONTINUOUS, name='p_C')
        p_D = model.addMVar((nESS, Num_T), lb=0.0, vtype=GRB.CONTINUOUS, name='p_D')
        e = model.addMVar((nESS, Num_T), lb=e_lb, ub=e_ub, vtype=GRB.CONTINUOUS, name='e')
        # Renewable active power actually injected (allows curtailment)
        p_R = model.addMVar((nbus, Num_T), lb=0.0, vtype=GRB.CONTINUOUS, name='p_R')

        # -----------------------------
        # Constraints
        # -----------------------------
        # Grid import/export split: p0 = p_B - p_S
        model.addConstr(p0 == p_B - p_S, name='con_grid_split')

        # Slack bus voltage reference (v = V0^2), here assume 1 p.u. squared
        model.addConstr(v[vref_idx, :] == 1.0, name='con_v_ref')

        # Voltage bounds (squared)
        vmin2 = (np.asarray(vmin, dtype=float) ** 2).reshape(-1, 1)
        vmax2 = (np.asarray(vmax, dtype=float) ** 2).reshape(-1, 1)
        model.addConstr(v >= vmin2, name='con_v_min')
        model.addConstr(v <= vmax2, name='con_v_max')

        # Generator limits
        if ngen > 0:
            model.addConstr(pg >= np.asarray(pgmin).reshape(-1, 1), name='con_pg_min')
            model.addConstr(pg <= np.asarray(pgmax).reshape(-1, 1), name='con_pg_max')
            model.addConstr(qg >= np.asarray(qgmin).reshape(-1, 1), name='con_qg_min')
            model.addConstr(qg <= np.asarray(qgmax).reshape(-1, 1), name='con_qg_max')

        # ESS power bounds
        model.addConstr(p_C <= np.asarray(P_CH).reshape(-1, 1), name='con_pC_max')
        model.addConstr(p_D <= np.asarray(P_DH).reshape(-1, 1), name='con_pD_max')

        # ESS energy dynamics & bounds
        # e[:,0] = E0 + pC*Tau*etaC - pD*Tau/etaD
        con_e_init = model.addConstr(
            e[:, 0] == np.asarray(E_0).reshape(-1) + p_C[:, 0] * Tau * Eta_C - p_D[:, 0] * Tau / Eta_D,
            name='con_e_init'
        )
        if Num_T > 1:
            model.addConstr(
                e[:, 1:] == e[:, :-1] + p_C[:, 1:] * Tau * Eta_C - p_D[:, 1:] * Tau / Eta_D,
                name='con_e_dyn'
            )
        # # e[:,T] = e[:,0]
        # con_e_cycle = model.addConstr(e[:, -1] == np.asarray(E_0).reshape(-1), name='con_e_cycle')

        model.addConstr(e >= np.asarray(E_L).reshape(-1, 1), name='con_e_min')
        model.addConstr(e <= np.asarray(E_H).reshape(-1, 1), name='con_e_max')

        # Renewable utilization upper bounds: p_R <= available renewable
        con_renew_cap = []
        for i in range(nbus):
            con_renew_cap_row = []
            for t in range(Num_T):
                con_renew_cap_row.append(
                    model.addConstr(
                        p_R[i, t] <= float(p_renew[i, t]),
                        name=f'con_renew_cap[{i},{t}]'
                    )
                )
            con_renew_cap.append(con_renew_cap_row)

        # LinDistFlow voltage drops: v_to = v_from - 2(R*p + X*q)
        for ell in range(nline):
            i = int(fbus[ell])
            j = int(tbus[ell])
            model.addConstr(
                v[j, :] == v[i, :] - 2.0 * (float(R[ell]) * p[ell, :] + float(X[ell]) * q[ell, :]),
                name=f'con_vdrop[{ell}]'
            )

        # # Line apparent power limits: p^2 + q^2 <= S^2
        # for ell in range(nline):
        #     s2 = float(S[ell]) ** 2
        #     for t in range(Num_T):
        #         p_et = p[ell, t].item()
        #         q_et = q[ell, t].item()
        #         model.addQConstr(p_et * p_et + q_et * q_et <= s2, name=f'con_lineS[{ell},{t}]')

        # Nodal balance constraints (store handles so they can be updated online)
        # For buses i != root:
        #   sum_in(p) + pg + p_renew + pD - pC - p_load = sum_out(p)
        # Using incidence matrices as in master.m:
        #   ito(:,i)'*p + igen(:,i)'*pg + iess(:,i)'*(pD - pC) == ifrom(:,i)'*p + (p_load - p_renew)
        root = int(vref_idx)
        con_p_balance = [[None for _ in range(Num_T)] for _ in range(nbus)]
        con_q_balance = [[None for _ in range(Num_T)] for _ in range(nbus)]

        for i in range(nbus):
            if i == root:
                continue
            ito_col = np.asarray(ito[:, i]).ravel()
            ifrom_col = np.asarray(ifrom[:, i]).ravel()
            igen_col = np.asarray(igen[:, i]).ravel() if ngen > 0 else np.zeros((0,), dtype=float)
            iess_col = np.asarray(iess[:, i]).ravel() if nESS > 0 else np.zeros((0,), dtype=float)

            for t in range(Num_T):
                # Active power
                lhs_p = ito_col @ p[:, t]
                if ngen > 0:
                    lhs_p = lhs_p + igen_col @ pg[:, t]
                if nESS > 0:
                    lhs_p = lhs_p + iess_col @ p_D[:, t] - iess_col @ p_C[:, t]

                rhs_p = ifrom_col @ p[:, t]
                rhs_const = float(p_load[i, t])
                con_p_balance[i][t] = model.addConstr(
                    lhs_p + p_R[i, t] == rhs_p + rhs_const,
                    name=f'con_pbal[{i},{t}]'
                )

                # Reactive power
                lhs_q = ito_col @ q[:, t]
                if ngen > 0:
                    lhs_q = lhs_q + igen_col @ qg[:, t]
                rhs_q = ifrom_col @ q[:, t]
                rhs_q_const = float(q_load[i, t])  # no reactive renew modeled
                con_q_balance[i][t] = model.addConstr(lhs_q == rhs_q + rhs_q_const, name=f'con_qbal[{i},{t}]')

        # Root bus (bus 0) grid injections equal outgoing flows
        for t in range(Num_T):
            model.addConstr(p0[t] == np.asarray(ifrom[:, root]).ravel() @ p[:, t], name=f'con_p0[{t}]')
            model.addConstr(q0[t] == np.asarray(ifrom[:, root]).ravel() @ q[:, t], name=f'con_q0[{t}]')

        # -----------------------------
        # Objective
        # -----------------------------
        elec_cost = (Lambda_B @ p_B - Lambda_S @ p_S) * Tau

        # Generator production cost (linear): sum_t sum_g cgen[g] * pg[g,t] * Tau
        # cgen comes from Case.processcase(); pg is in p.u. on baseMVA (same as network)
        gen_cost = 0.0
        if ngen > 0:
            cgen_vec = np.asarray(cgen, dtype=float).ravel()  # (ngen,)
            for g in range(ngen):
                gen_cost += float(cgen_vec[g]) * pg[g, :].sum() * Tau

        # Carbon emission cost:
        # sum_t sum_g carbon_price * co2gen[g] * pg[g,t] * Tau
        co2_cost = 0.0
        if ngen > 0:
            co2gen_vec = np.asarray(co2gen, dtype=float).ravel()  # (ngen,)
            carbon_price = float(np.asarray(mpc.get('co2_price', 0.0), dtype=float).ravel()[0])
            for g in range(ngen):
                co2_cost += carbon_price * float(co2gen_vec[g]) * pg[g, :].sum() * Tau

        # ESS degradation penalty: sum_i theta_i * sum_t (pC+pD)*Tau / E_norm_i
        deg_cost = 0.0
        for e_i in range(nESS):
            deg_cost += float(Theta[e_i]) * (p_C[e_i, :].sum() + p_D[e_i, :].sum()) * Tau

        model.setObjective(elec_cost + gen_cost + co2_cost + deg_cost, GRB.MINIMIZE)
        model.update()

        # Keep handles for later updates
        self.model = model
        self._vars = {
            'p_B': p_B, 'p_S': p_S, 'p0': p0, 'q0': q0,
            'v': v, 'p': p, 'q': q, 'pg': pg, 'qg': qg,
            'p_C': p_C, 'p_D': p_D, 'e': e, 'p_R': p_R
        }
        self._constr = {
            'con_p_balance': con_p_balance,
            'con_q_balance': con_q_balance,
            'con_e_init': con_e_init,
            # 'con_e_cycle': con_e_cycle,
            'con_renew_cap': con_renew_cap,
        }
        self._cache = {
            'nbus': nbus, 'nline': nline, 'ngen': ngen, 'nESS': nESS,
            'E_0': E_0, 'E_L': E_L, 'E_H': E_H,
            'C_nom': C_nom, 'E_norm': E_norm,
            'ess_bus': ess_bus,
            'P_CH_nom': P_CH,
            'P_DH_nom': P_DH,
            'cgen': np.asarray(cgen, dtype=float).ravel(),
        }

    def _status_name(self, status: int) -> str:
        return {
            GRB.LOADED: "LOADED",
            GRB.OPTIMAL: "OPTIMAL",
            GRB.INFEASIBLE: "INFEASIBLE",
            GRB.INF_OR_UNBD: "INF_OR_UNBD",
            GRB.UNBOUNDED: "UNBOUNDED",
            GRB.CUTOFF: "CUTOFF",
            GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
            GRB.NODE_LIMIT: "NODE_LIMIT",
            GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
            GRB.INTERRUPTED: "INTERRUPTED",
            GRB.NUMERIC: "NUMERIC",
            GRB.SUBOPTIMAL: "SUBOPTIMAL",
            GRB.INPROGRESS: "INPROGRESS",
            GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
            GRB.WORK_LIMIT: "WORK_LIMIT",
            GRB.MEM_LIMIT: "MEM_LIMIT",
        }.get(int(status), str(status))

    def _retry_after_numeric(self):
        # Fallback solve for numerically difficult QCP snapshots.
        self.model.reset()
        self.model.setParam(GRB.Param.NumericFocus, 3)
        self.model.setParam(GRB.Param.Aggregate, 0)
        self.model.setParam(GRB.Param.Presolve, 1)
        self.model.setParam(GRB.Param.Method, 1)  # dual simplex
        self.model.optimize()

    def model_optimize(self, day: int | None = None, time: int | None = None):
        """
        Solve model, return first-step actions and optional trajectories.
        """
        self.model.optimize()
        status = int(self.model.Status)

        # Re-solve with DualReductions disabled to disambiguate INF_OR_UNBD.
        if status == GRB.INF_OR_UNBD:
            self.model.setParam(GRB.Param.DualReductions, 0)
            self.model.optimize()
            status = int(self.model.Status)
        if status == GRB.NUMERIC:
            self._retry_after_numeric()
            status = int(self.model.Status)
            if status == GRB.INF_OR_UNBD:
                self.model.setParam(GRB.Param.DualReductions, 0)
                self.model.optimize()
                status = int(self.model.Status)

        # Only read primal values when a solution is available.
        feasible_statuses = {
            GRB.OPTIMAL,
            GRB.SUBOPTIMAL,
            GRB.TIME_LIMIT,
            GRB.ITERATION_LIMIT,
            GRB.NODE_LIMIT,
            GRB.SOLUTION_LIMIT,
        }
        has_solution = (self.model.SolCount > 0) and (status in feasible_statuses)
        if not has_solution:
            status_name = self._status_name(status)
            where = f" (day={day}, time={time})" if (day is not None and time is not None) else ""
            if status == GRB.INFEASIBLE:
                iis_hint = ""
                try:
                    iis_path = f"debug_dispatch_infeasible_day{day}_time{time}.ilp" if (day is not None and time is not None) else "debug_dispatch_infeasible.ilp"
                    self.model.computeIIS()
                    self.model.write(iis_path)
                    iis_hint = f" IIS written to {iis_path}."
                except Exception:
                    iis_hint = " Failed to write IIS file."
                raise RuntimeError(
                    f"Gurobi returned INFEASIBLE{where}.{iis_hint}"
                )
            raise RuntimeError(
                f"Gurobi did not return a usable primal solution{where} (status={status_name}, code={status})."
            )

        Num_T = int(self.param_fixed['Num_T'])
        nESS = int(self._cache['nESS'])

        p_B = np.array([self._vars['p_B'][t].X for t in range(Num_T)], dtype=float)
        p_S = np.array([self._vars['p_S'][t].X for t in range(Num_T)], dtype=float)

        p_C = np.zeros((nESS, Num_T), dtype=float)
        p_D = np.zeros((nESS, Num_T), dtype=float)
        e   = np.zeros((nESS, Num_T), dtype=float)
        p_R = np.zeros((self._cache['nbus'], Num_T), dtype=float)

        pg_traj = np.zeros((self._cache['ngen'], self.param_fixed['Num_T']))
        for g in range(self._cache['ngen']):
            for t in range(self.param_fixed['Num_T']):
                pg_traj[g, t] = float(self._vars['pg'][g, t].X)

        for i in range(nESS):
            for t in range(Num_T):
                p_C[i, t] = float(self._vars['p_C'][i, t].X)
                p_D[i, t] = float(self._vars['p_D'][i, t].X)
                e[i, t]   = float(self._vars['e'][i, t].X)
        for i in range(self._cache['nbus']):
            for t in range(Num_T):
                p_R[i, t] = float(self._vars['p_R'][i, t].X)

        results = {
            # first-step (for MPC apply)
            'p_B_0': float(p_B[0]),
            'p_S_0': float(p_S[0]),
            'p_C_0': p_C[:, 0].copy(),
            'p_D_0': p_D[:, 0].copy(),
            'e_0':   e[:, 0].copy(),
            'pg_0':  pg_traj[:, 0].copy(),
            'p_R_0': p_R[:, 0].copy(),

            # trajectories (for logging)
            'p_B_traj': p_B,
            'p_S_traj': p_S,
            'p_C_traj': p_C,
            'p_D_traj': p_D,
            'e_traj':   e,
            'pg_traj': pg_traj,
            'p_R_traj': p_R,

            'obj': float(self.model.ObjVal),
        }
        return results


    def model_update_T(self, day: int, time: int, E_0):
        """
        Update time-varying parameters for MPC at (day, time):
        - RHS of nodal power balances using Case.processcase with
        daily_load_curve = P_L_set[time,:,day]
        daily_renew_curve = P_R_set[time,:,day]
        - RHS of ESS initial energy (con_e_init) and cycle (con_e_cycle)
        - Objective coefficients for p_B / p_S based on TOU shift by 'time'
        """

        Num_T = int(self.param_fixed['Num_T'])
        Tau = float(np.asarray(self.param_fixed['Tau']).ravel()[0])
        mpc = self.param_fixed['mpc']

        # ---- 1) Extract horizon curves ----
        P_L_set = self.param_predicted['P_L_set']  # (Num_T, Num_T, Num_D)
        P_R_set = self.param_predicted['P_R_set']  # (Num_T, Num_T, Num_D)

        daily_load_curve = np.asarray(P_L_set[time, :, day], dtype=float).ravel()
        daily_renew_curve = np.asarray(P_R_set[time, :, day], dtype=float).ravel()

        # ---- 2) Build bus-level injections ----
        (ntime, nbus, vref, vref_idx, vmax, vmin,
            p_load, q_load, p_renew,
            nline, R, X, S, ifrom, ito, fbus, tbus,
            ess_bus, nESS, iess,
            ngen, qgmax, qgmin, pgmax, pgmin, cgen, co2gen, igen) = Case.processcase(
            mpc, daily_load_curve, daily_renew_curve
        )
        # RHS constants (renewable is represented by decision variable p_R)
        inj_p = p_load  # (nbus, Num_T)
        inj_q = q_load  # (nbus, Num_T)

        # ---- 3) Update nodal balance RHS ----
        con_p_balance = self._constr['con_p_balance']
        con_q_balance = self._constr['con_q_balance']
        root = int(vref_idx)
        for i in range(nbus):
            if i == root:
                continue
            for t in range(Num_T):
                con_p_balance[i][t].RHS = float(inj_p[i, t])
                con_q_balance[i][t].RHS = float(inj_q[i, t])

        # ---- 3.1) Update renewable availability upper bounds ----
        con_renew_cap = self._constr['con_renew_cap']
        for i in range(nbus):
            for t in range(Num_T):
                con_renew_cap[i][t].RHS = float(p_renew[i, t])

        # ---- 4) Update ESS initial energy RHS (vector) ----
        nESS = int(self._cache['nESS'])
        E0 = np.asarray(E_0, dtype=float).ravel()
        if E0.size == 1:
            E0 = np.repeat(E0.item(), nESS)
        if E0.size != nESS:
            raise ValueError(f"E_0 size {E0.size} != nESS {nESS}")

        # con_e_init: e[:,0] == E0 + ...
        # con_e_cycle: e[:,-1] == E0
        con_e_init = self._constr['con_e_init']
        con_e_init.RHS = E0
        # con_e_cycle = self._constr['con_e_cycle']
        # con_e_cycle.RHS = E0

        # ---- 5) Update objective coefficients for p_B/p_S ----
        Lambda_B = np.asarray(self.param_fixed['Lambda_B'], dtype=float).ravel()
        Lambda_S = np.asarray(self.param_fixed['Lambda_S'], dtype=float).ravel()

        idx = (np.arange(Num_T) + time) % Num_T
        lamB = Lambda_B[idx]
        lamS = Lambda_S[idx]

        for t in range(Num_T):
            self._vars['p_B'][t].Obj = float(lamB[t] * Tau)
            self._vars['p_S'][t].Obj = float(-lamS[t] * Tau)

        self.model.update()


    def model_update_changing(self):
        """
        Update SOH-dependent bounds (energy/power) without rebuilding model.
        We update variable bounds directly:
        - e bounds: [E_L, E_H]
        - p_C/p_D upper bounds: P_CH, P_DH

        Note: model_init computed C_nom in p.u. units (in _cache['C_nom']).
            E_L = 0.5*C_nom*(1-soh), E_H = 0.5*C_nom*(1+soh)
        """
        Num_T = int(self.param_fixed['Num_T'])
        soh_ess = np.asarray(self.param_changing['soh_ess'], dtype=float).ravel()

        C_nom = np.asarray(self._cache['C_nom'], dtype=float).ravel()  # (nESS,)
        if soh_ess.size != C_nom.size:
            raise ValueError("soh_ess size mismatch with C_nom")

        E_L = 0.5 * C_nom * (1.0 - soh_ess)
        E_H = 0.5 * C_nom * (1.0 + soh_ess)

        # power bounds
        P_CH_nom = np.asarray(self._cache.get('P_CH_nom', None))
        P_DH_nom = np.asarray(self._cache.get('P_DH_nom', None))
        if P_CH_nom is None or P_DH_nom is None:
            P_CH_nom = np.array([max(self._vars['p_C'][i, 0].UB, 0.0) for i in range(C_nom.size)], dtype=float)
            P_DH_nom = np.array([max(self._vars['p_D'][i, 0].UB, 0.0) for i in range(C_nom.size)], dtype=float)

        P_CH = P_CH_nom
        P_DH = P_DH_nom

        # store for logging
        self.param_changing['E_L'] = E_L
        self.param_changing['E_H'] = E_H
        self.param_changing['P_CH'] = P_CH
        self.param_changing['P_DH'] = P_DH

        # update bounds for all time steps
        nESS = int(C_nom.size)
        for i in range(nESS):
            for t in range(Num_T):
                self._vars['e'][i, t].LB = float(E_L[i])
                self._vars['e'][i, t].UB = float(E_H[i])
                self._vars['p_C'][i, t].UB = float(P_CH[i])
                self._vars['p_D'][i, t].UB = float(P_DH[i])

        self.model.update()

    def mpc(self, day: int, E_0, progress_every_t: int = 0):
        """
        24-step MPC for one day.
        E_0: scalar or (nESS,) array, in same p.u. energy unit as model.
        """
        Num_T = int(self.param_fixed['Num_T'])
        nESS = int(self._cache['nESS'])

        E0 = np.asarray(E_0, dtype=float).ravel()
        if E0.size == 1:
            E0 = np.repeat(E0.item(), nESS)

        p_B_traj = np.zeros((Num_T,), dtype=float)
        p_S_traj = np.zeros((Num_T,), dtype=float)
        p_C_traj = np.zeros((nESS, Num_T), dtype=float)
        p_D_traj = np.zeros((nESS, Num_T), dtype=float)
        e_traj   = np.zeros((nESS, Num_T), dtype=float)
        pg_traj = np.zeros((self._cache['ngen'], self.param_fixed['Num_T']), dtype=float)

        for time in range(Num_T):
            step = time + 1
            if progress_every_t > 0 and (step == 1 or step == Num_T or step % progress_every_t == 0):
                print(f"[progress] day {day + 1} hour {step}/{Num_T}", flush=True)

            # print("time: " + str(time))
            # print(E0)
            # update model parameters for this horizon
            self.model_update_T(day=day, time=time, E_0=E0)

            res = self.model_optimize(day=day, time=time)

            # log first-step action
            p_B_traj[time] = res['p_B_0']
            p_S_traj[time] = res['p_S_0']
            p_C_traj[:, time] = res['p_C_0']
            p_D_traj[:, time] = res['p_D_0']
            e_traj[:, time]   = res['e_0']
            pg_traj[:, time] = res['pg_0']

            # advance E0 to next step: use model state at step 0
            E0 = res['e_0'].copy()

        Tau = float(np.asarray(self.param_fixed['Tau']).ravel()[0])

        # generator cost
        cgen_vec = np.asarray(self._cache.get('cgen', np.zeros((0,))), dtype=float).ravel()
        if cgen_vec.size > 0:
            # pg_traj: (ngen, T)
            gen_cost = float(np.sum(cgen_vec.reshape(-1, 1) * pg_traj)) * Tau
        else:
            gen_cost = 0.0

        # carbon emission cost
        co2gen_vec = np.asarray(self.param_fixed['mpc'].get('genco2', np.zeros((0, 1))), dtype=float).reshape(-1)
        carbon_price = float(np.asarray(self.param_fixed['mpc'].get('co2_price', 0.0), dtype=float).ravel()[0])
        if co2gen_vec.size > 0:
            co2_cost = float(np.sum((carbon_price * co2gen_vec).reshape(-1, 1) * pg_traj)) * Tau
        else:
            co2_cost = 0.0

        C_nom = np.asarray(self._cache['C_nom'], dtype=float).ravel()  # (nESS,)
        EFC = (p_C_traj.sum(axis=1) + p_D_traj.sum(axis=1)) / 2 * Tau / C_nom

        results = {
            'p_B_traj': p_B_traj,
            'p_S_traj': p_S_traj,
            'p_C_traj': p_C_traj,
            'p_D_traj': p_D_traj,
            'e_traj': e_traj,
            'pg_traj': pg_traj,
            'elec_cost': float(self.param_fixed['Lambda_B'] @ p_B_traj * Tau - self.param_fixed['Lambda_S'] @ p_S_traj * Tau),
            'gen_cost': gen_cost,
            'co2_cost': co2_cost,
            'E_end': E0.copy(),
            'EFC': EFC,
        }
        return results


    def aging(self, EFC):
        """
        Battery-level degradation sampling (per battery), then aggregate:
        battery -> pack(min) -> ESS(mean)
        """
        soh_bat = self.param_changing['soh_battery']  # (nPack, Num_Series)
        EFC = np.asarray(EFC, dtype=float).ravel()
        pack_efc = np.repeat(EFC, self.param_fixed['mpc']['ess'][:, 1].astype(int))

        num_new_pack = 0
        for p in range(soh_bat.shape[0]):
            r_vec = np.asarray(self.gen_quantile.gen(soh_bat[p, :]), dtype=float).ravel()
            soh_new = soh_bat[p, :] - r_vec * pack_efc[p] * self.param_fixed['Multiples']
            if np.any(soh_new < self.param_fixed['Min_SOH']):
                num_new_pack += 1
                soh_bat[p, :] = 1.0
            else:
                soh_bat[p, :] = soh_new

        self.param_changing['soh_battery'] = soh_bat
        self.update_soh()
        self.model_update_changing()
        return num_new_pack

    def simulate(self):
        """
        Simulate Num_D days lifecycle.
        """
        Num_D = int(self.param_fixed['Num_D'])
        nESS = int(self._cache['nESS'])

        E0 = np.asarray(self._cache['E_0'], dtype=float).ravel()
        if E0.size == 1:
            E0 = np.repeat(E0.item(), nESS)

        cost_oper_traj = np.zeros((Num_D,), dtype=float)
        cost_pack_traj = np.zeros((Num_D,), dtype=float)
        soh_ess_traj = np.zeros((Num_D, nESS), dtype=float)

        for day in range(Num_D):
            print("day: " + str(day))
            self.model_init()
            res = self.mpc(day=day, E_0=E0)
            E0 = res['E_end'].copy()

            cost_pack_traj[day] = self.aging(res['EFC']) * self.param_fixed['Cost_E'] * self.param_fixed['Num_Series']

            cost_oper_traj[day] = (res['elec_cost'] + res['gen_cost'] + res['co2_cost']) * float(self.param_fixed['Multiples']) * self.param_fixed['mpc']['baseMVA'] * 1e3

            soh_ess_traj[day, :] = self.param_changing['soh_ess']

        recycle = np.sum((self.param_changing['soh_pack'] - self.param_fixed['Min_SOH']) / (1.0 - self.param_fixed['Min_SOH'])) * self.param_fixed['Cost_E'] * self.param_fixed['Num_Series'] * 0.3

        results = {
            'cost_oper_traj': cost_oper_traj,
            'cost_pack_traj': cost_pack_traj,
            'recycle': recycle,
            'soh_ess_traj': soh_ess_traj,
        }        

        total_cost = np.sum((cost_oper_traj + cost_pack_traj) / (1.0 + float(self.param_fixed['IR'])) ** np.arange(Num_D)) - recycle / (1.0 + float(self.param_fixed['IR'])) ** Num_D

        return results, total_cost
