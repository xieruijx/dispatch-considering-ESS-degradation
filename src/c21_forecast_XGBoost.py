### Training the forecasting model for battery degradation and test the forecasting performance
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor
import seaborn as sns

from utils.predict import Predict

random_state = 42
n_estimators = 100
early_stopping_rounds = 20
learning_rate = 0.02
max_depth = 3

df = pd.read_csv('data/processed/degradation.csv')
X = df[['Initial SOH']].to_numpy()
y = np.array(df['Rate']) # SOH degradation rate

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=random_state)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=random_state)

print(X_train.shape)
print(X_val.shape)
print(X_test.shape)

quantiles = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

# ## Training
# models = {}
# for q in quantiles:
#     model = XGBRegressor(
#         objective='reg:quantileerror',
#         quantile_alpha=q, 
#         n_estimators=n_estimators, 
#         max_depth=max_depth,
#         early_stopping_rounds=early_stopping_rounds,
#         learning_rate=learning_rate,
#         random_state=random_state,
#         n_jobs=-1,
#         reg_alpha=0.1,    
#         reg_lambda=1.0,    
#         monotone_constraints='(-1)'
#     )

#     model.fit(
#         X_train, y_train,
#         eval_set=[(X_val, y_val)],
#         verbose=10
#     )
#     models[q] = model

#     model.save_model('data/trained/xgb_model_q' + str(q) + '.json')

## Validation
Predictor = Predict(quantiles)
y_val_preds = Predictor.predict_quantiles(X_val)

def cal_Wasserstein(real_value, pred_values, quantiles):
    result = 0.0
    i = 1
    while i < len(quantiles):
        if pred_values[i] < real_value:
            result += (pred_values[i] - pred_values[i-1]) * quantiles[i-1]
            i += 1
        else:
            break
    if i == len(quantiles):
        return result
    elif pred_values[i-1] < real_value:
        result += (real_value - pred_values[i-1]) * quantiles[i-1] + (pred_values[i] - real_value) * (1 - quantiles[i-1])
        i += 1
    while i < len(quantiles):
        if pred_values[i - 1] >= real_value:
            result += (pred_values[i] - pred_values[i-1]) * (1 - quantiles[i-1])
            i += 1
        else:
            break
    if i != len(quantiles):
        print('Error in calculating Wasserstein distance!')
    return result

Set_Wasserstein = np.zeros(len(y_val))
for i in range(len(y_val)):
    real_value = y_val[i]
    pred_values = np.array([y_val_preds[q][i] for q in quantiles])
    Set_Wasserstein[i] = cal_Wasserstein(real_value, pred_values, quantiles)

mean_Wasserstein = np.mean(Set_Wasserstein)
print("Mean Wasserstein Distance on Validation Set:", mean_Wasserstein)
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 6))
sns.kdeplot(Set_Wasserstein, fill=True, color="skyblue", bw_adjust=0.5)
plt.title("Density Distribution of Wasserstein Distance on Validation Set")
plt.xlabel("Value")
plt.ylabel("Density")
plt.show()

def quantile_loss(q, y_true, y_pred):
    error = y_true - y_pred
    return np.mean(np.where(error < 0, q * -error, (1 - q) * error))

for q in quantiles:
    loss = quantile_loss(q, y_val, y_val_preds[q])
    print(f"Quantile {q} Validation Loss: {loss:.4f}")

print("Median Prediction Metrics:")
print("MSE:", mean_squared_error(y_val, y_val_preds[0.5]))
print("MAE:", mean_absolute_error(y_val, y_val_preds[0.5]))
print("RMSE:", np.sqrt(mean_squared_error(y_val, y_val_preds[0.5])))

## Visualization
y_test_preds = Predictor.predict_quantiles(X_test)

plt.rcParams['font.family'] = 'Times New Roman' 
plt.rcParams['pdf.fonttype'] = 42 
plt.rcParams['ps.fonttype'] = 42
fontsize_large = 14
fontsize_small = 12

# # Prediction interval (100 samples)
# fig, ax = plt.subplots(figsize=(6, 4)) 

# sample_range = range(100)
# ax.fill_between(sample_range, 
#                 y_test_preds[0.1][:100], 
#                 y_test_preds[0.9][:100],
#                 color="#94D1FF", 
#                 alpha=0.8, 
#                 label='80% Prediction Interval')

# median_line = ax.plot(sample_range, y_test_preds[0.5][:100], 
#                      color='green',
#                      linewidth=1.5, 
#                      label='Median Prediction')

# actual_points = ax.plot(sample_range, y_test[:100], 
#                        'o', 
#                        color='black',
#                        markersize=4,
#                        markeredgewidth=0.5,
#                        markeredgecolor='white',
#                        alpha=0.7,
#                        label='Actual Values')

# coverage = np.mean((y_test[:100] <= y_test_preds[0.9][:100]) & 
#                    (y_test[:100] >= y_test_preds[0.1][:100]))
# ax.text(0.02, 0.92, 
#         f'Coverage: {coverage:.0%}',
#         transform=ax.transAxes,
#         fontsize=fontsize_small,
#         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

# ax.set_xlabel('Sample Index', fontsize=fontsize_large, labelpad=10)
# ax.set_ylabel('SOH Degradation Rate (1/EFC)', fontsize=fontsize_large, labelpad=10)
# ax.tick_params(axis='both', which='major', labelsize=fontsize_small)

# legend = ax.legend(frameon=True, 
#                   loc='upper right',
#                   fontsize=fontsize_small,
#                   framealpha=0.9,
#                   edgecolor='none')
# legend.get_frame().set_facecolor('white')

# ax.grid(True, linestyle='--', alpha=0.3)

# plt.tight_layout(pad=1.5)

# plt.savefig('figure/prediction_interval_band_100.pdf', 
#             format='pdf', 
#             dpi=600, 
#             bbox_inches='tight',
#             transparent=False)
# plt.close()

# # Sorted prediction intervals
# sort_idx = np.argsort(y_test)
# y_test_sorted = y_test[sort_idx]
# for q in quantiles:
#     y_test_preds[q] = y_test_preds[q][sort_idx]

# colors = ["#b8e3fe", "#1C86D7"]
# cmap = LinearSegmentedColormap.from_list("diverging", colors)
# paired_colors = [cmap(i) for i in np.linspace(0, 1, 9)] 

# fig, ax = plt.subplots(figsize=(6, 4))

# ax.plot(y_test_preds[0.50], color="#047AD3", linewidth=1, 
#         linestyle='-', label='Median (50%)')

# ax.plot(np.arange(len(y_test_sorted)), y_test_sorted, 
#                        'o', 
#                        color='black',
#                        markersize=2,
#                        markeredgewidth=0,
#                        alpha=0.7,
#                        label='Actual Values')

# quantile_pairs = [(0.05, 0.95), (0.10, 0.90), (0.15, 0.85), 
#                   (0.20, 0.80), (0.25, 0.75), (0.30, 0.70),
#                   (0.35, 0.65), (0.40, 0.60), (0.45, 0.55)]
# for i, (q_low, q_high) in enumerate(quantile_pairs):
#     ax.fill_between(np.arange(len(y_test_sorted)),
#                    y_test_preds[q_low],
#                    y_test_preds[q_high],
#                    color=paired_colors[i],
#                    alpha=0.7,
#                    label=f'{int(q_low*100)}-{int(q_high*100)}%' if i%2==0 else "") 

# handles, labels = ax.get_legend_handles_labels()

# ax.legend(handles[2::2] + [handles[0], handles[1]], 
#           labels[2::2] + [labels[0], labels[1]],
#           frameon=True, framealpha=0.9,
#           loc='upper left', ncol=2, fontsize=fontsize_small)
# ax.set_xlabel('Sorted Sample Index', fontsize=fontsize_large, labelpad=8)
# ax.set_ylabel('SOH Degradation Rate (1/EFC)', fontsize=fontsize_large, labelpad=8)
# ax.tick_params(axis='both', which='major', labelsize=fontsize_small)

# sm = plt.cm.ScalarMappable(cmap=cmap.reversed(), norm=plt.Normalize(vmin=5, vmax=95))
# cbar = plt.colorbar(sm, ax=ax, pad=0.02)
# cbar.set_label('Prediction Interval Width (%)', rotation=270, fontsize=fontsize_small, labelpad=15)

# ax.grid(True, linestyle='--', alpha=0.3)

# plt.tight_layout()
# plt.savefig('figure/nested_quantiles.pdf', dpi=600, bbox_inches='tight')
# plt.close()

# Error distribution
median = y_test_preds[0.5]

fig, ax = plt.subplots(figsize=(6, 2.5))

errors = y_test - median

hist = sns.histplot(
    errors,
    kde=True,
    color="#047AD3", 
    edgecolor='white',
    linewidth=0.5,
    alpha=0.7,
    stat='probability',  
    bins=30,
    ax=ax
)

kde_line = ax.lines[0]  
kde_line.set_label('Kernel Density Estimation')  
kde_line.set_color('green') 
kde_line.set_linewidth(2)

ax.axvline(0, 
           color='black',  
           linestyle='--', 
           linewidth=2,
           label='Zero Error')

ax.axvline(np.percentile(errors, 10), 
           color='#ff7f0e', 
           linestyle=':', 
           linewidth=2,
           alpha=0.8,
           label='10th/90th Percentile')
ax.axvline(np.percentile(errors, 90),
           color='#ff7f0e',
           linestyle=':', 
           linewidth=2,
           alpha=0.8)

ax.set_xlabel('Median Prediction Error (1/EFC)', fontsize=fontsize_large, labelpad=10)
ax.set_ylabel('Probability', fontsize=fontsize_large, labelpad=10)
ax.tick_params(axis='both', which='major', labelsize=fontsize_small)

ax.legend(frameon=True, 
          framealpha=0.9,
          loc='upper right',
          fontsize=fontsize_small)

buffer = 0.1 * (np.max(errors) - np.min(errors))
ax.set_xlim(np.min(errors) - buffer, np.max(errors) + buffer)
ax.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('figure/error_distribution.pdf', 
            dpi=600, 
            bbox_inches='tight', 
            facecolor='white')
plt.close()

# ## Feature importance analysis
# importance = Predictor.get_model(0.5).get_score(importance_type='weight')

# importance_df = pd.DataFrame({
#     'feature': list(importance.keys()),
#     'importance': list(importance.values())
# }).sort_values('importance', ascending=False)
# print(importance_df)

# ## Predict
# new_sample = np.array([[0.9]])  

# pred = Predictor.predict_quantiles(new_sample)
# predictions = {
#     '10th_percentile': pred[0.1][0],
#     'median': pred[0.5][0],
#     '90th_percentile': pred[0.9][0]
# }

# print("New Sample Prediction:")
# for k, v in predictions.items():
#     print(f"{k}: {v:.8f}")

# ## Optimize hyperparameters
# param_grid = {
#     'n_estimators': [100, 200, 500, 1000],
#     'learning_rate': [0.01, 0.02, 0.05, 0.1],
#     'max_depth': [3, 4, 5],
#     'early_stopping_rounds': [20, 30, 50],
# }

# model = XGBRegressor(objective='reg:quantileerror', quantile_alpha=0.5)

# grid = GridSearchCV(
#     estimator=model,
#     param_grid=param_grid,
#     scoring='neg_mean_absolute_error',  
#     cv=5,
#     verbose=1
# )

# grid.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=10)

# print("Best parameters found: ", grid.best_params_)
