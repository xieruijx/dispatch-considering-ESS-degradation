### Generate degradatio data from ref_dchg.csv and CyclingParameters.csv
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

ref_dchg = pd.read_csv('data/processed/ref_dchg.csv')
cycling_params = pd.read_csv('data/raw/LFPdata/CyclingParameters.csv')

ref_dchg['Cell Number'] = ref_dchg['Cell Number'].astype(int)
cycling_params['Cell ID'] = cycling_params['Cell ID'].astype(int)

df = pd.merge(ref_dchg, cycling_params[['Cell ID', 'DoD 1']], 
              left_on='Cell Number', right_on='Cell ID', how='left')
print(df)

NOMINAL_CAPACITY = 1.2

results = []

for i in range(1, len(df)):
    prev_row = df.iloc[i-1]
    curr_row = df.iloc[i]
    
    if prev_row['Cell Number'] == curr_row['Cell Number']:
        dod = curr_row['DoD 1']
        
        efc = dod * curr_row['Num Cycles']
        
        soh_prev = prev_row['Capacity (Ah)'] / NOMINAL_CAPACITY
        soh_curr = curr_row['Capacity (Ah)'] / NOMINAL_CAPACITY
        soh_delta = soh_prev - soh_curr
        
        rate = soh_delta / efc if efc != 0 else 0
        
        if ~np.isnan(rate) and rate < 0.0005 and rate >= 0:
            results.append({
                'Cell Number': curr_row['Cell Number'],
                'Initial SOH': soh_prev,
                'EFC': efc,
                'Final SOH': soh_curr,
                'Rate': rate
            })

degradation_df = pd.DataFrame(results)
degradation_df = degradation_df[['Initial SOH', 'Rate']]
degradation_df.to_csv('data/processed/degradation.csv', index=False)

print(degradation_df)
print(np.max(degradation_df['Rate']))
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 6))

sns.kdeplot(degradation_df['Rate'], fill=True, color="skyblue", bw_adjust=0.5)

plt.title("Density Distribution of Battery Data")
plt.xlabel("Value")
plt.ylabel("Density")
plt.show()
