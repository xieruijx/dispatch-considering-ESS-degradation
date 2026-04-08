### The basic settings
import numpy as np

class Case(object):
    """
    Case class for basic settings
    """

    @staticmethod
    def _build_num_t_24_case(mpc):
        """
        Shared 24 h case builder.
        """
        # Fixed parameters
        param_fixed = {}
        
        param_fixed['Num_D'] = 40 # Number of stages
        param_fixed['Num_T'] = 24 # Number of periods in MPC
        param_fixed['Tau'] = np.array(1) # Period length
        param_fixed['Lambda_B'] = 0.30 * np.ones((24,))
        param_fixed['Lambda_S'] = 0.15 * np.ones((24,))
        # param_fixed['Lambda_B'] = np.array([0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.20, 0.20, 0.20, 0.20]) 
        # param_fixed['Lambda_S'] = param_fixed['Lambda_B']
        # param_fixed['Lambda_S'] = np.array([0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.12, 0.12, 0.12, 0.12])
        param_fixed['Multiples'] = 92 # Number of days in one stage
        param_fixed['IR'] = np.array(0.008) # Interest rate for a horizon

        param_fixed['Num_Series'] = 320 # Number of batteries in series in a battery pack
        param_fixed['Init_E_L'] = np.array(0) # Lower bound of battery energy
        param_fixed['Init_E_H'] = np.array(1.2) # Upper bound of battery energy
        param_fixed['Cost_E'] = np.array(0.55) # $/battery
        param_fixed['Min_SOH'] = np.array(0.8)
        param_fixed['Init_Eta_C'] = np.array(0.95)
        param_fixed['Init_Eta_D'] = np.array(0.95)
        param_fixed['Init_P_CH'] = np.array(7.68)
        param_fixed['Init_P_DH'] = np.array(7.68)

        param_fixed['mpc'] = mpc

        # Predicted parameters
        P_L_typical = np.array([0.33, 0.27, 0.27, 0.3, 0.33, 0.40, 0.47, 0.50, 0.53, 0.54, 0.56, 0.57, 0.67, 0.70, 0.8, 0.87, 1.00, 0.93, 0.87, 0.8, 0.73, 0.6, 0.47, 0.40])
        P_R_typical = np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 1.00, 0.98, 0.92, 0.80, 0.60, 0.35, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00])
        sigma = np.linspace(0, 0.3, param_fixed['Num_T'])

        np.random.seed(42)

        P_L_real = np.zeros((param_fixed['Num_T'], 2 * param_fixed['Num_D']))
        P_R_real = np.zeros((param_fixed['Num_T'], 2 * param_fixed['Num_D']))
        for day in range(2 * param_fixed['Num_D']):
            P_L_real[:, day] = P_L_typical * np.random.normal(1, 0.2, param_fixed['Num_T'])
            P_R_real[:, day] = P_R_typical * np.random.normal(1, 0.2, param_fixed['Num_T'])

        P_L_predict = np.zeros((param_fixed['Num_T'], param_fixed['Num_T'], 2 * param_fixed['Num_D'])) # Duration, time, day
        P_R_predict = np.zeros((param_fixed['Num_T'], param_fixed['Num_T'], 2 * param_fixed['Num_D']))
        for day in range(2 * param_fixed['Num_D']):
            for time in range(param_fixed['Num_T']):
                P_L_predict[time, :, day] = P_L_real[:, day] * np.random.normal(1, sigma[time], param_fixed['Num_T'])
                P_R_predict[time, :, day] = P_R_real[:, day] * np.random.normal(1, sigma[time], param_fixed['Num_T'])

        P_L_set = np.zeros((param_fixed['Num_T'], param_fixed['Num_T'], 2 * param_fixed['Num_D'])) # Duration, time, day
        P_R_set = np.zeros((param_fixed['Num_T'], param_fixed['Num_T'], 2 * param_fixed['Num_D']))
        for time in range(param_fixed['Num_T']):
            P_L_set[time, :param_fixed['Num_T']-time, :] = P_L_predict[time, time:, :]
            P_L_set[time, param_fixed['Num_T']-time:, :] = P_L_predict[time, :time, :]
            P_R_set[time, :param_fixed['Num_T']-time, :] = P_R_predict[time, time:, :]
            P_R_set[time, param_fixed['Num_T']-time:, :] = P_R_predict[time, :time, :]
        P_L_set = np.minimum(P_L_set, 1.0)
        P_L_set = np.maximum(P_L_set, 0.0)
        P_R_set = np.minimum(P_R_set, 1.0)
        P_R_set = np.maximum(P_R_set, 0.0)

        param_predicted = {}
        param_predicted['P_L_set'] = P_L_set[:, :, :param_fixed['Num_D']]
        param_predicted['P_R_set'] = P_R_set[:, :, :param_fixed['Num_D']]

        param_test = {}
        param_test['P_L_set'] = P_L_set[:, :, param_fixed['Num_D']:]
        param_test['P_R_set'] = P_R_set[:, :, param_fixed['Num_D']:]

        return param_fixed, param_predicted, param_test

    @staticmethod
    def Num_T_24():
        """
        24 h case on the 33-bus system.
        """
        return Case._build_num_t_24_case(Case.parameter33())

    @staticmethod
    def Num_T_24_large():
        """
        24 h case on the IEEE 123-node system.
        """
        return Case._build_num_t_24_case(Case.parameter123())
    
    @staticmethod
    def case33bw():
        """
        Power flow data for 33-bus distribution system from Baran & Wu
        Translated from MATPOWER case33bw.m to Python.
        """

        mpc = {}

        # MATPOWER Case Format : Version 2
        mpc["version"] = "2"

        #-----  Power Flow Data  -----#
        # system MVA base
        mpc["baseMVA"] = 10.0

        # bus data
        # bus_i type Pd Qd Gs Bs area Vm Va baseKV zone Vmax Vmin
        # (Pd and Qd are specified in kW & kVAr here, converted to MW & MVAr below)
        mpc["bus"] = np.array([
            [1,  3,   0,   0,   0,   0, 1, 1, 0, 12.66, 1, 1.0, 1.0],
            [2,  1, 100,  60,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [3,  1,  90,  40,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [4,  1, 120,  80,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [5,  1,  60,  30,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [6,  1,  60,  20,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [7,  1, 200, 100,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [8,  1, 200, 100,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [9,  1,  60,  20,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [10, 1,  60,  20,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [11, 1,  45,  30,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [12, 1,  60,  35,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [13, 1,  60,  35,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [14, 1, 120,  80,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [15, 1,  60,  10,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [16, 1,  60,  20,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [17, 1,  60,  20,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [18, 1,  90,  40,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [19, 1,  90,  40,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [20, 1,  90,  40,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [21, 1,  90,  40,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [22, 1,  90,  40,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [23, 1,  90,  50,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [24, 1, 420, 200,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [25, 1, 420, 200,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [26, 1,  60,  25,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [27, 1,  60,  25,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [28, 1,  60,  20,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [29, 1, 120,  70,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [30, 1, 200, 600,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [31, 1, 150,  70,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [32, 1, 210, 100,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
            [33, 1,  60,  40,   0,   0, 1, 1, 0, 12.66, 1, 1.1, 0.9],
        ], dtype=float)

        # generator data
        # bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin Pc1 Pc2 Qc1min Qc1max Qc2min Qc2max
        # ramp_agc ramp_10 ramp_30 ramp_q apf
        mpc["gen"] = np.array([
            [1, 0, 0, 10, -10, 1, 100, 1, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        ], dtype=float)

        # branch data
        # fbus tbus r x b rateA rateB rateC ratio angle status angmin angmax
        # (r and x specified in ohms here, converted to p.u. below)
        mpc["branch"] = np.array([
            [1,  2, 0.0922, 0.0470, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [2,  3, 0.4930, 0.2511, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [3,  4, 0.3660, 0.1864, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [4,  5, 0.3811, 0.1941, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [5,  6, 0.8190, 0.7070, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [6,  7, 0.1872, 0.6188, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [7,  8, 0.7114, 0.2351, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [8,  9, 1.0300, 0.7400, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [9, 10, 1.0440, 0.7400, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [10, 11, 0.1966, 0.0650, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [11, 12, 0.3744, 0.1238, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [12, 13, 1.4680, 1.1550, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [13, 14, 0.5416, 0.7129, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [14, 15, 0.5910, 0.5260, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [15, 16, 0.7463, 0.5450, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [16, 17, 1.2890, 1.7210, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [17, 18, 0.7320, 0.5740, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [2, 19, 0.1640, 0.1565, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [19, 20, 1.5042, 1.3554, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [20, 21, 0.4095, 0.4784, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [21, 22, 0.7089, 0.9373, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [3, 23, 0.4512, 0.3083, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [23, 24, 0.8980, 0.7091, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [24, 25, 0.8960, 0.7011, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [6, 26, 0.2030, 0.1034, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [26, 27, 0.2842, 0.1447, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [27, 28, 1.0590, 0.9337, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [28, 29, 0.8042, 0.7006, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [29, 30, 0.5075, 0.2585, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [30, 31, 0.9744, 0.9630, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [31, 32, 0.3105, 0.3619, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [32, 33, 0.3410, 0.5302, 0, 0, 0, 0, 0, 0, 1, -360, 360],
            [21,  8, 2.0000, 2.0000, 0, 0, 0, 0, 0, 0, 0, -360, 360],
            [9,  15, 2.0000, 2.0000, 0, 0, 0, 0, 0, 0, 0, -360, 360],
            [12, 22, 2.0000, 2.0000, 0, 0, 0, 0, 0, 0, 0, -360, 360],
            [18, 33, 0.5000, 0.5000, 0, 0, 0, 0, 0, 0, 0, -360, 360],
            [25, 29, 0.5000, 0.5000, 0, 0, 0, 0, 0, 0, 0, -360, 360],
        ], dtype=float)

        #-----  OPF Data  -----#
        # generator cost data
        # 1 startup shutdown n x1 y1 ... xn yn
        # 2 startup shutdown n c(n-1) ... c0
        mpc["gencost"] = np.array([
            [2, 0, 0, 3, 0, 20, 0]
        ], dtype=float)

        # ---- post-processing to match MATLAB code ----
        # constants for column indices in bus and branch matrices
        # to avoid depending on idx_bus / idx_brch helpers, we hardcode:
        # bus:   0    1   2   3   4  5   6   7   8   9      10   11   12
        # cols: bus_i type Pd  Qd  Gs Bs area Vm  Va baseKV zone Vmax Vmin
        PD = 2
        QD = 3
        BASE_KV = 9

        # branch: 0    1    2   3   4  5     6     7     8     9      10      11      12
        # cols:  fbus tbus r   x   b  rateA rateB rateC ratio angle  status  angmin  angmax
        BR_R = 2
        BR_X = 3

        # convert branch impedances from Ohms to p.u.
        Vbase = mpc["bus"][0, BASE_KV] * 1e3  # in Volts
        Sbase = mpc["baseMVA"] * 1e6          # in VA
        z_base = Vbase ** 2 / Sbase
        mpc["branch"][:, [BR_R, BR_X]] = mpc["branch"][:, [BR_R, BR_X]] / z_base

        # convert loads from kW to MW (and kVAr to MVAr)
        mpc["bus"][:, [PD, QD]] = mpc["bus"][:, [PD, QD]] / 1e3

        return mpc
    
    @staticmethod
    def parameter33():
        """
        Python translation of parameter33.m for the 33-bus Baran & Wu system.
        Returns:
            ntime, nbus, vref, vmax, vmin, p_load, q_load,
            nline, R, X, S, ifrom, ito,
            ngen, qgmax, qgmin, pgmax, pgmin, cgen, igen,
            cgrid, ninterval, toub, cref, xib, nappro, GammaT, GammaB
        """

        # Load base case
        mpc = Case.case33bw()

        # ----- generator data override -----
        # bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin ...
        mpc["gen"] = np.array([
            [2, 0, 0, 2, -2, 1, 100, 1, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [3, 0, 0, 3, -3, 1, 100, 1, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [6, 0, 0, 3, -3, 1, 100, 1, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=float)

        # ----- generator cost data override -----
        # 2 startup shutdown n c2 c1 c0
        mpc["gencost"] = np.array([
            [2, 0, 0, 3, 0, 0.23, 0],
            [2, 0, 0, 3, 0, 0.22, 0],
            [2, 0, 0, 3, 0, 0.24, 0],
        ], dtype=float)

        mpc["genco2"] = np.array([
            [0.4],
            [0.6],
            [0.4],
        ], dtype=float)

        # Carbon price used in objective term.
        # Unit here is assumed USD/kgCO2 so that genco2=0.4~0.6 can be interpreted as kgCO2/kWh.
        # 0.03 USD/kgCO2 ~= 30 USD/tCO2, close to recent U.S. compliance market prices.
        mpc['co2_price'] = np.array(0.03)

        # ----- renewable generation data -----
        # bus, power
        mpc["renew"] = np.array([
            [16, 1.2],
            [24, 1.6],
            [30, 1.0],
        ], dtype=float)

        # ----- ess data -----
        # bus, number of battery packs
        mpc['ess'] = np.array([
            [16, 6000],
            [24, 8000],
            [30, 5000],
        ], dtype=float)
        mpc['pack'] = np.repeat(mpc['ess'][:, 0].astype(int), mpc['ess'][:, 1].astype(int))

        # ----- branch data: set rateA = baseMVA -----
        # column 6 in MATLAB → index 5 in Python
        mpc["branch"][:, 5] = mpc["baseMVA"]

        return mpc

    @staticmethod
    def processcase(mpc, daily_load_curve, daily_renew_curve):
        """
        Build time-series network/DER data from a MATPOWER-style case.

        - Loads are modeled as bus-level active/reactive injections over time.
        - Renewables are modeled as bus-level active injections over time.

        Parameters
        ----------
        mpc : dict
            MATPOWER-style case.
        daily_load_curve : array-like, shape (ntime,)
            Multipliers applied to base bus loads.
        daily_renew_curve : array-like, shape (ntime,)
            Multipliers applied to base renewable capacities.

        Returns
        -------
        ntime : int
        nbus : int
        vref : ndarray
            0-based index(es) of reference bus(es) (type == 3 in MATPOWER).
        vmax, vmin : ndarray, shape (nbus,)
            Voltage magnitude limits (per-unit, not squared).
        p_load, q_load : ndarray, shape (nbus, ntime)
            Bus active/reactive loads in p.u.
        p_renew : ndarray, shape (nbus, ntime)
            Bus renewable active injections in p.u.
        nline : int
        R, X, S : ndarray, shape (nline,)
            Line resistance/reactance and apparent power limits in p.u.
        ifrom, ito : ndarray, shape (nline, nbus)
            Line-to-bus incidence matrices for 'from' and 'to' ends.
        ngen : int
        qgmax, qgmin, pgmax, pgmin : ndarray, shape (ngen,)
            Generator limits in p.u.
        cgen : ndarray
            Generator cost parameter (kept for compatibility).
        igen : ndarray, shape (ngen, nbus)
            Generator-to-bus incidence matrix.
        """

        daily_load_curve = np.asarray(daily_load_curve, dtype=float).ravel()
        daily_renew_curve = np.asarray(daily_renew_curve, dtype=float).ravel()

        # ---- Time ----
        ntime = int(daily_load_curve.size)
        if daily_renew_curve.size != ntime:
            raise ValueError(
                f"daily_renew_curve length {daily_renew_curve.size} != daily_load_curve length {ntime}"
            )

        # ---- Bus ----
        nbus = int(mpc["bus"].shape[0])

        # Reference bus index (type == 3)
        vref = np.where(mpc["bus"][:, 1] == 3)[0]  # 0-based indices
        # Choose a single reference bus
        if isinstance(vref, (list, tuple, np.ndarray)) and len(vref) > 0:
            vref_idx = int(np.asarray(vref).ravel()[0])
        else:
            vref_idx = 0

        # Voltage limits (per-unit)
        vmax = mpc["bus"][:, 11].astype(float)  # MATLAB col 12
        vmin = mpc["bus"][:, 12].astype(float)  # MATLAB col 13
        # vmin = np.zeros_like(vmin, dtype=float)

        # Base loads (p.u.)
        baseMVA = float(mpc["baseMVA"])
        p_base = mpc["bus"][:, 2].astype(float) / baseMVA
        q_base = mpc["bus"][:, 3].astype(float) / baseMVA

        # Time-varying loads (nbus x ntime)
        p_load = np.outer(p_base, daily_load_curve)
        q_load = np.outer(q_base, daily_load_curve)

        # ---- Renewables (bus-level) ----
        # mpc['renew'] columns: [bus, capacity]
        bus_ids = mpc["bus"][:, 0].astype(int)
        bus_idx_map = {bus_id: idx for idx, bus_id in enumerate(bus_ids)}

        renew = np.asarray(mpc.get("renew", np.zeros((0, 2))), dtype=float)
        if renew.size == 0:
            p_renew = np.zeros((nbus, ntime), dtype=float)
        else:
            renew_bus = np.array([bus_idx_map[int(bus)] for bus in renew[:, 0]], dtype=int)
            renew_cap = renew[:, 1].astype(float) / baseMVA  # p.u. at multiplier=1
            renew_unit = np.outer(renew_cap, daily_renew_curve)  # (nrenew x ntime)

            # map units to buses
            p_renew = np.zeros((nbus, ntime), dtype=float)
            for r_i, b in enumerate(renew_bus):
                if 0 <= b < nbus:
                    p_renew[b, :] += renew_unit[r_i, :]

        # ---- Branch ----
        in_service = mpc["branch"][:, 10] == 1  # status col (MATLAB 11)
        branch = mpc["branch"][in_service, :]
        nline = int(branch.shape[0])

        R = branch[:, 2].astype(float)
        X = branch[:, 3].astype(float)
        S = (branch[:, 5].astype(float) / baseMVA)  # p.u.

        ifrom = np.zeros((nline, nbus), dtype=int)
        ito = np.zeros((nline, nbus), dtype=int)
        for line in range(nline):
            fb = bus_idx_map[int(branch[line, 0])]
            tb = bus_idx_map[int(branch[line, 1])]
            if 0 <= fb < nbus:
                ifrom[line, fb] = 1
            if 0 <= tb < nbus:
                ito[line, tb] = 1

        # Line from/to indices (0-based) for voltage drop constraints
        fbus = np.argmax(ifrom, axis=1).astype(int)
        tbus = np.argmax(ito, axis=1).astype(int)

        # ESS-to-bus incidence (nESS x nbus)
        ess_bus = np.array([bus_idx_map[int(bus)] for bus in mpc['ess'][:, 0]], dtype=int)
        nESS = int(ess_bus.size)
        iess = np.zeros((nESS, nbus), dtype=int)
        for e_i, b in enumerate(ess_bus):
            if 0 <= int(b) < nbus:
                iess[e_i, int(b)] = 1

        # ---- Generator ----
        ngen = int(mpc["gen"].shape[0]) if "gen" in mpc else 0
        if ngen == 0:
            qgmax = qgmin = pgmax = pgmin = cgen = co2gen = np.zeros((0,), dtype=float)
            igen = np.zeros((0, nbus), dtype=int)
        else:
            qgmax = mpc["gen"][:, 3].astype(float) / baseMVA
            qgmin = mpc["gen"][:, 4].astype(float) / baseMVA
            pgmax = mpc["gen"][:, 8].astype(float) / baseMVA
            pgmin = mpc["gen"][:, 9].astype(float) / baseMVA

            cgen = np.asarray(mpc.get("gencost", np.zeros((ngen, 6))))[:, 5].astype(float)
            co2gen = np.asarray(mpc.get("genco2", np.zeros((ngen, 1))))[:, 0].astype(float)

            igen = np.zeros((ngen, nbus), dtype=int)
            for g in range(ngen):
                gb = bus_idx_map[int(mpc["gen"][g, 0])]
                if 0 <= gb < nbus:
                    igen[g, gb] = 1

        return (ntime, nbus, vref, vref_idx, vmax, vmin,
                p_load, q_load, p_renew,
                nline, R, X, S, ifrom, ito, fbus, tbus,
                ess_bus, nESS, iess,
                ngen, qgmax, qgmin, pgmax, pgmin, cgen, co2gen, igen)

    @staticmethod
    def case123():
        """
        Power flow data for a simplified/balanced IEEE 123-bus distribution feeder.
        Translated from MATLAB file grid_IEEE123_complete.m to Python.

        Notes
        -----
        1) This is the simplified MATPOWER-style balanced version of IEEE 123,
           not the original OpenDSS unbalanced 3-phase feeder.
        2) Capacitors are stored in mpc["caps"].
        3) Regulators are stored in mpc["regs"].
        """

        mpc = {}

        # MATPOWER Case Format : Version 2
        mpc["version"] = "2"

        # ----- Power Flow Data ----- #
        # system MVA base
        mpc["baseMVA"] = 1.0

        # bus data
        # bus_i type Pd Qd Gs Bs area Vm Va baseKV zone Vmax Vmin
        mpc["bus"] = np.array([
            [1,   1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [2,   1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [3,   1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [4,   1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [5,   1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [6,   1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [7,   1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [8,   1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [9,   1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [10,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [11,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [12,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [13,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [14,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [15,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [16,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [17,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [18,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [19,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [20,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [21,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [22,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [23,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [24,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [25,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [26,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [27,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [28,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [29,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [30,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [31,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [32,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [33,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [34,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [35,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [36,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [37,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [38,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [39,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [40,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [41,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [42,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [43,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [44,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [45,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [46,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [47,  1, 0.1050, 0.0750, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [48,  1, 0.2100, 0.1500, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [49,  1, 0.1400, 0.0950, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [50,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [51,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [52,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [53,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [54,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [55,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [56,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [57,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [58,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [59,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [60,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [61,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [62,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [63,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [64,  1, 0.0750, 0.0350, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [65,  1, 0.1400, 0.1000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [66,  1, 0.0750, 0.0350, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [67,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [68,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [69,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [70,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [71,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [72,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [73,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [74,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [75,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [76,  1, 0.2450, 0.1800, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [77,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [78,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [79,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [80,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [81,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [82,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [83,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [84,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [85,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [86,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [87,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [88,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [89,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [90,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [91,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [92,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [93,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [94,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [95,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [96,  1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [97,  1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [98,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [99,  1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [100, 1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [101, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [102, 1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [103, 1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [104, 1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [105, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [106, 1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [107, 1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [108, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [109, 1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [110, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [111, 1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [112, 1, 0.0200, 0.0100, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [113, 1, 0.0400, 0.0200, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [114, 3, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.0, 1.0],
            [300, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [250, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [450, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [151, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [135, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [160, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [152, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [149, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
            [197, 1, 0.0000, 0.0000, 0, 0, 1, 1, 0, 4.16, 1, 1.2, 0.8],
        ], dtype=float)

        # capacitor data
        # bus, total cap (sum over three phases) [MVAr]
        mpc["caps"] = np.array([
            [83, 0.600],
            [88, 0.050],
            [90, 0.050],
            [92, 0.050],
        ], dtype=float)

        # voltage regulator data
        # bus, ratio
        mpc["regs"] = np.array([
            [9,  1.0],
            [26, 1.0],
            [67, 1.0],
        ], dtype=float)

        # generator data
        # bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin Pc1 Pc2 Qc1min Qc1max Qc2min Qc2max
        # ramp_agc ramp_10 ramp_30 ramp_q apf
        mpc["gen"] = np.array([
            [114, 0, 0, 200, -200, 1, 1, 1, 200, -200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1,   0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [2,   0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [4,   0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [5,   0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [6,   0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [7,   0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [9,   0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [10,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [11,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [12,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [16,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [17,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [19,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [20,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [22,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [24,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [28,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [29,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [30,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [31,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [32,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [33,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [34,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [35,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [37,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [38,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [39,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [41,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [42,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [43,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [45,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [46,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [47,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [48,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [49,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [50,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [51,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [52,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [53,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [55,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [56,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [58,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [59,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [60,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [61,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [62,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [63,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [64,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [65,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [66,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [68,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [69,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [70,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [71,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [73,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [74,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [75,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [76,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [77,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [79,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [80,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [82,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [83,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [84,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [85,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [86,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [87,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [88,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [90,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [92,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [94,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [95,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [96,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [98,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [99,  0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [100, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [102, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [103, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [104, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [106, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [107, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [109, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [111, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [112, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [113, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=float)

        # branch data
        # fbus tbus r x b rateA rateB rateC ratio angle status angmin angmax
        mpc["branch"] = np.array([
            [1, 2, 0.002545703, 0.002580752, 0.00000259216, 0, 0, 0, 0, 0, 1, -360, 360],
            [1, 3, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [1, 7, 0.001502404, 0.003539317, 0.00000558155, 0, 0, 0, 0, 0, 1, -360, 360],
            [3, 4, 0.002909375, 0.002949431, 0.00000296247, 0, 0, 0, 0, 0, 1, -360, 360],
            [3, 5, 0.004727735, 0.004792825, 0.00000481401, 0, 0, 0, 0, 0, 1, -360, 360],
            [5, 6, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [7, 8, 0.001001603, 0.002359545, 0.00000372103, 0, 0, 0, 0, 0, 1, -360, 360],
            [8, 12, 0.003273047, 0.003318109, 0.00000333278, 0, 0, 0, 0, 0, 1, -360, 360],
            [8, 9, 0.003273047, 0.003318109, 0.00000333278, 0, 0, 0, 0, 0, 1, -360, 360],
            [8, 13, 0.001502404, 0.003539317, 0.00000558155, 0, 0, 0, 0, 0, 1, -360, 360],
            [9, 14, 0.006182422, 0.006267540, 0.00000629525, 0, 0, 0, 0, 0, 1, -360, 360],
            [13, 34, 0.002182031, 0.002212073, 0.00000222185, 0, 0, 0, 0, 0, 1, -360, 360],
            [13, 18, 0.004212870, 0.009464061, 0.00001617235, 0, 0, 0, 0, 0, 1, -360, 360],
            [14, 11, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [14, 10, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [15, 16, 0.005455079, 0.005530182, 0.00000555463, 0, 0, 0, 0, 0, 1, -360, 360],
            [15, 17, 0.005091407, 0.005161504, 0.00000518432, 0, 0, 0, 0, 0, 1, -360, 360],
            [18, 19, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [18, 21, 0.001531953, 0.003441477, 0.00000588086, 0, 0, 0, 0, 0, 1, -360, 360],
            [19, 20, 0.004727735, 0.004792825, 0.00000481401, 0, 0, 0, 0, 0, 1, -360, 360],
            [21, 22, 0.007637110, 0.007742255, 0.00000777648, 0, 0, 0, 0, 0, 1, -360, 360],
            [21, 23, 0.001276627, 0.002867897, 0.00000490071, 0, 0, 0, 0, 0, 1, -360, 360],
            [23, 24, 0.008000782, 0.008110934, 0.00000814679, 0, 0, 0, 0, 0, 1, -360, 360],
            [23, 25, 0.001404290, 0.003154687, 0.00000539078, 0, 0, 0, 0, 0, 1, -360, 360],
            [25, 26, 0.001752804, 0.004129203, 0.00000586814, 0, 0, 0, 0, 0, 1, -360, 360],
            [25, 28, 0.001021302, 0.002294318, 0.00000392057, 0, 0, 0, 0, 0, 1, -360, 360],
            [26, 27, 0.001377204, 0.003244374, 0.00000461068, 0, 0, 0, 0, 0, 1, -360, 360],
            [26, 31, 0.003273047, 0.003318109, 0.00000333278, 0, 0, 0, 0, 0, 1, -360, 360],
            [27, 33, 0.007273438, 0.007373577, 0.00000740617, 0, 0, 0, 0, 0, 1, -360, 360],
            [28, 29, 0.001531953, 0.003441477, 0.00000588086, 0, 0, 0, 0, 0, 1, -360, 360],
            [29, 30, 0.001787278, 0.004015056, 0.00000686100, 0, 0, 0, 0, 0, 1, -360, 360],
            [31, 32, 0.004364063, 0.004424146, 0.00000444370, 0, 0, 0, 0, 0, 1, -360, 360],
            [34, 15, 0.001454688, 0.001474715, 0.00000148123, 0, 0, 0, 0, 0, 1, -360, 360],
            [35, 36, 0.003255208, 0.007668520, 0.00001089797, 0, 0, 0, 0, 0, 1, -360, 360],
            [35, 40, 0.001252003, 0.002949431, 0.00000465129, 0, 0, 0, 0, 0, 1, -360, 360],
            [36, 37, 0.004364063, 0.004424146, 0.00000444370, 0, 0, 0, 0, 0, 1, -360, 360],
            [36, 38, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [38, 39, 0.004727735, 0.004792825, 0.00000481401, 0, 0, 0, 0, 0, 1, -360, 360],
            [40, 41, 0.004727735, 0.004792825, 0.00000481401, 0, 0, 0, 0, 0, 1, -360, 360],
            [40, 42, 0.001252003, 0.002949431, 0.00000465129, 0, 0, 0, 0, 0, 1, -360, 360],
            [42, 43, 0.007273438, 0.007373577, 0.00000740617, 0, 0, 0, 0, 0, 1, -360, 360],
            [42, 44, 0.001001603, 0.002359545, 0.00000372103, 0, 0, 0, 0, 0, 1, -360, 360],
            [44, 45, 0.002909375, 0.002949431, 0.00000296247, 0, 0, 0, 0, 0, 1, -360, 360],
            [44, 47, 0.001252003, 0.002949431, 0.00000465129, 0, 0, 0, 0, 0, 1, -360, 360],
            [45, 46, 0.004364063, 0.004424146, 0.00000444370, 0, 0, 0, 0, 0, 1, -360, 360],
            [47, 48, 0.000757604, 0.001748482, 0.00000265341, 0, 0, 0, 0, 0, 1, -360, 360],
            [47, 49, 0.001262674, 0.002914136, 0.00000442235, 0, 0, 0, 0, 0, 1, -360, 360],
            [49, 50, 0.001262674, 0.002914136, 0.00000442235, 0, 0, 0, 0, 0, 1, -360, 360],
            [50, 51, 0.001262674, 0.002914136, 0.00000442235, 0, 0, 0, 0, 0, 1, -360, 360],
            [52, 53, 0.001001603, 0.002359545, 0.00000372103, 0, 0, 0, 0, 0, 1, -360, 360],
            [53, 54, 0.000626002, 0.001474715, 0.00000232564, 0, 0, 0, 0, 0, 1, -360, 360],
            [54, 55, 0.001377204, 0.003244374, 0.00000511642, 0, 0, 0, 0, 0, 1, -360, 360],
            [54, 57, 0.001767743, 0.004079790, 0.00000619129, 0, 0, 0, 0, 0, 1, -360, 360],
            [55, 56, 0.001377204, 0.003244374, 0.00000511642, 0, 0, 0, 0, 0, 1, -360, 360],
            [57, 58, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [57, 60, 0.003788021, 0.008742408, 0.00001326705, 0, 0, 0, 0, 0, 1, -360, 360],
            [58, 59, 0.003636719, 0.003686788, 0.00000370309, 0, 0, 0, 0, 0, 1, -360, 360],
            [60, 62, 0.004161214, 0.002057761, 0.00005508310, 0, 0, 0, 0, 0, 1, -360, 360],
            [62, 63, 0.002912850, 0.001440433, 0.00003855817, 0, 0, 0, 0, 0, 1, -360, 360],
            [63, 64, 0.005825700, 0.002880866, 0.00007711634, 0, 0, 0, 0, 0, 1, -360, 360],
            [64, 65, 0.007074064, 0.003498194, 0.00009364127, 0, 0, 0, 0, 0, 1, -360, 360],
            [65, 66, 0.005409579, 0.002675090, 0.00007160803, 0, 0, 0, 0, 0, 1, -360, 360],
            [67, 68, 0.002909375, 0.002949431, 0.00000296247, 0, 0, 0, 0, 0, 1, -360, 360],
            [67, 72, 0.001388941, 0.003205550, 0.00000486459, 0, 0, 0, 0, 0, 1, -360, 360],
            [67, 97, 0.001262674, 0.002914136, 0.00000442235, 0, 0, 0, 0, 0, 1, -360, 360],
            [68, 69, 0.004000391, 0.004055467, 0.00000407340, 0, 0, 0, 0, 0, 1, -360, 360],
            [69, 70, 0.004727735, 0.004792825, 0.00000481401, 0, 0, 0, 0, 0, 1, -360, 360],
            [70, 71, 0.004000391, 0.004055467, 0.00000407340, 0, 0, 0, 0, 0, 1, -360, 360],
            [72, 73, 0.004000391, 0.004055467, 0.00000407340, 0, 0, 0, 0, 0, 1, -360, 360],
            [72, 76, 0.001010139, 0.002331309, 0.00000353788, 0, 0, 0, 0, 0, 1, -360, 360],
            [73, 74, 0.005091407, 0.005161504, 0.00000518432, 0, 0, 0, 0, 0, 1, -360, 360],
            [74, 75, 0.005818751, 0.005898861, 0.00000592494, 0, 0, 0, 0, 0, 1, -360, 360],
            [76, 77, 0.002003205, 0.004719089, 0.00000744206, 0, 0, 0, 0, 0, 1, -360, 360],
            [76, 86, 0.003535486, 0.008159581, 0.00001238258, 0, 0, 0, 0, 0, 1, -360, 360],
            [77, 78, 0.000500801, 0.001179772, 0.00000186052, 0, 0, 0, 0, 0, 1, -360, 360],
            [78, 79, 0.001126803, 0.002654488, 0.00000418616, 0, 0, 0, 0, 0, 1, -360, 360],
            [78, 80, 0.002378806, 0.005603918, 0.00000883745, 0, 0, 0, 0, 0, 1, -360, 360],
            [80, 81, 0.002378806, 0.005603918, 0.00000883745, 0, 0, 0, 0, 0, 1, -360, 360],
            [81, 82, 0.001252003, 0.002949431, 0.00000465129, 0, 0, 0, 0, 0, 1, -360, 360],
            [81, 84, 0.009819142, 0.009954328, 0.00000999833, 0, 0, 0, 0, 0, 1, -360, 360],
            [82, 83, 0.001252003, 0.002949431, 0.00000465129, 0, 0, 0, 0, 0, 1, -360, 360],
            [84, 85, 0.006909766, 0.007004898, 0.00000703587, 0, 0, 0, 0, 0, 1, -360, 360],
            [86, 87, 0.002253606, 0.005308975, 0.00000837232, 0, 0, 0, 0, 0, 1, -360, 360],
            [87, 88, 0.002545703, 0.002580752, 0.00000259216, 0, 0, 0, 0, 0, 1, -360, 360],
            [87, 89, 0.001377204, 0.003244374, 0.00000511642, 0, 0, 0, 0, 0, 1, -360, 360],
            [89, 90, 0.003273047, 0.003318109, 0.00000333278, 0, 0, 0, 0, 0, 1, -360, 360],
            [89, 91, 0.001126803, 0.002654488, 0.00000418616, 0, 0, 0, 0, 0, 1, -360, 360],
            [91, 92, 0.004364063, 0.004424146, 0.00000444370, 0, 0, 0, 0, 0, 1, -360, 360],
            [91, 93, 0.001126803, 0.002654488, 0.00000418616, 0, 0, 0, 0, 0, 1, -360, 360],
            [93, 94, 0.004000391, 0.004055467, 0.00000407340, 0, 0, 0, 0, 0, 1, -360, 360],
            [93, 95, 0.001502404, 0.003539317, 0.00000558155, 0, 0, 0, 0, 0, 1, -360, 360],
            [95, 96, 0.002909375, 0.002949431, 0.00000296247, 0, 0, 0, 0, 0, 1, -360, 360],
            [97, 98, 0.001388941, 0.003205550, 0.00000486459, 0, 0, 0, 0, 0, 1, -360, 360],
            [98, 99, 0.002777882, 0.006411099, 0.00000972917, 0, 0, 0, 0, 0, 1, -360, 360],
            [99, 100, 0.001515208, 0.003496963, 0.00000530682, 0, 0, 0, 0, 0, 1, -360, 360],
            [101, 102, 0.003273047, 0.003318109, 0.00000333278, 0, 0, 0, 0, 0, 1, -360, 360],
            [101, 105, 0.001388941, 0.003205550, 0.00000486459, 0, 0, 0, 0, 0, 1, -360, 360],
            [102, 103, 0.004727735, 0.004792825, 0.00000481401, 0, 0, 0, 0, 0, 1, -360, 360],
            [103, 104, 0.010182813, 0.010323007, 0.00001036864, 0, 0, 0, 0, 0, 1, -360, 360],
            [105, 106, 0.003273047, 0.003318109, 0.00000333278, 0, 0, 0, 0, 0, 1, -360, 360],
            [105, 108, 0.001641476, 0.003788377, 0.00000574906, 0, 0, 0, 0, 0, 1, -360, 360],
            [106, 107, 0.008364454, 0.008479613, 0.00000851710, 0, 0, 0, 0, 0, 1, -360, 360],
            [108, 109, 0.006546094, 0.006636219, 0.00000666556, 0, 0, 0, 0, 0, 1, -360, 360],
            [109, 110, 0.004364063, 0.004424146, 0.00000444370, 0, 0, 0, 0, 0, 1, -360, 360],
            [110, 111, 0.008364454, 0.008479613, 0.00000851710, 0, 0, 0, 0, 0, 1, -360, 360],
            [110, 112, 0.001818360, 0.001843394, 0.00000185154, 0, 0, 0, 0, 0, 1, -360, 360],
            [112, 113, 0.007637110, 0.007742255, 0.00000777648, 0, 0, 0, 0, 0, 1, -360, 360],
            [113, 61, 0.004727735, 0.004792825, 0.00000481401, 0, 0, 0, 0, 0, 1, -360, 360],

            [18, 135, 1e-8, 1e-7, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [135, 35, 0.001894011, 0.004371204, 0.00000663353, 0, 0, 0, 0, 0, 1, -360, 360],

            [114, 149, 1e-9, 1e-8, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [149, 1, 0.002003205, 0.004719089, 0.00000744206, 0, 0, 0, 0, 0, 1, -360, 360],

            [13, 152, 1e-8, 1e-7, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [152, 52, 0.002003205, 0.004719089, 0.00000744206, 0, 0, 0, 0, 0, 1, -360, 360],

            [60, 160, 1e-9, 1e-8, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [160, 67, 0.001752804, 0.004129203, 0.00000651181, 0, 0, 0, 0, 0, 1, -360, 360],

            [97, 197, 1e-9, 1e-8, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [197, 101, 0.001262674, 0.002914136, 0.00000442235, 0, 0, 0, 0, 0, 1, -360, 360],

            [108, 300, 0.001010139 * 5, 0.002331309 * 5, 0.00000353788 * 5, 0, 0, 0, 0, 0, 1, -360, 360],
            [100, 450, 0.001010139 * 4, 0.002331309 * 4, 0.00000353788 * 4, 0, 0, 0, 0, 0, 1, -360, 360],
            [30, 250, 0.001021302, 0.002294318, 0.00000392057, 0, 0, 0, 0, 0, 1, -360, 360],
            [51, 151, 0.001262674 * 2, 0.002914136 * 2, 0.00000442235 * 2, 0, 0, 0, 0, 0, 1, -360, 360],
        ], dtype=float)

        # ----- OPF Data ----- #
        # generator cost data
        # 1 startup shutdown n x1 y1 ... xn yn
        # 2 startup shutdown n c(n-1) ... c0
        mpc["gencost"] = np.vstack([
            np.array([[2, 0, 0, 3, 0, 1, 0]], dtype=float),
            np.tile(np.array([[2, 0, 0, 3, 0, 0, 0]], dtype=float), (mpc["gen"].shape[0] - 1, 1))
        ])

        return mpc

    @staticmethod
    def parameter123():
        """
        IEEE 123-node feeder with the extra fields required by Dispatch.
        """
        mpc = Case.case123()

        mpc["gen"] = np.array([
            [25, 0, 0, 2.0, -2.0, 1, 100, 1, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [67, 0, 0, 3.0, -3.0, 1, 100, 1, 1.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [114, 0, 0, 4.0, -4.0, 1, 100, 1, 1.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=float)

        mpc["gencost"] = np.array([
            [2, 0, 0, 3, 0, 0.23, 0],
            [2, 0, 0, 3, 0, 0.22, 0],
            [2, 0, 0, 3, 0, 0.24, 0],
        ], dtype=float)

        mpc["genco2"] = np.array([
            [0.4],
            [0.6],
            [0.4],
        ], dtype=float)
        mpc["co2_price"] = np.array(0.03)

        mpc["renew"] = np.array([
            [49, 1.2],
            [76, 1.6],
            [113, 1.0],
        ], dtype=float)

        mpc["ess"] = np.array([
            [49, 6000],
            [76, 8000],
            [113, 5000],
        ], dtype=float)
        mpc["pack"] = np.repeat(mpc["ess"][:, 0].astype(int), mpc["ess"][:, 1].astype(int))

        # The raw feeder data carries zero thermal ratings; use loose finite limits for LinDistFlow.
        mpc["branch"][:, 5] = 10.0 * mpc["baseMVA"]

        return mpc
