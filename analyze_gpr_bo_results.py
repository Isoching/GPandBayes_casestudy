import numpy as np
from sklearn.metrics import mean_squared_error

d = np.load('gpr_bo_results.npz')
train_sizes = d['train_sizes']
r2_curve = d['r2_curve']
rmse_curve = d['rmse_curve']
x_grid = d['x_grid']
y_grid_true = d['y_grid_true']
y_grid_mean = d['y_grid_mean']
y_grid_std = d['y_grid_std']
X_train = d['X_train']
y_train = d['y_train']
X_test = d['X_test']
y_test = d['y_test']
best_y_history = d['best_y_history']
selected_x_history = d['selected_x_history']
mu_final = d['mu_final']
std_final = d['std_final']
ucb_final = d['ucb_final']
X_bo = d['X_bo']
y_bo = d['y_bo']

print('Plot 1: Learning curve (R2)')
best_idx = int(np.argmax(r2_curve))
print(f'  train_sizes = {train_sizes.tolist()}')
print(f'  r2_curve = {np.round(r2_curve,4).tolist()}')
print(f'  best R2 = {r2_curve[best_idx]:.4f} at training size {train_sizes[best_idx]}')
print(f'  R2 change first->last = {r2_curve[-1]-r2_curve[0]:.4f}')

print('\nPlot 2: Error curve (RMSE)')
best_idx_rmse = int(np.argmin(rmse_curve))
print(f'  rmse_curve = {np.round(rmse_curve,4).tolist()}')
print(f'  best RMSE = {rmse_curve[best_idx_rmse]:.4f} at training size {train_sizes[best_idx_rmse]}')
print(f'  RMSE change first->last = {rmse_curve[0]-rmse_curve[-1]:.4f}')

print('\nPlot 3: Fitted function (GPR mean vs true)')
mse_grid = mean_squared_error(y_grid_true, y_grid_mean)
coverage = np.mean((y_grid_true >= (y_grid_mean - 1.96*y_grid_std)) & (y_grid_true <= (y_grid_mean + 1.96*y_grid_std)))
print(f'  Grid MSE (mean vs true) = {mse_grid:.6f}')
print(f'  Fraction of true values inside 95% CI = {coverage:.3f}')

print('\nPlot 4: BO progress (best y so far)')
print(f'  best_y_history = {np.round(best_y_history,4).tolist()}')
impr_iters = np.where(np.diff(best_y_history) > 1e-12)[0] + 1
print(f'  iterations with improvement: {impr_iters.tolist()}')
print(f'  initial best = {best_y_history[0]:.4f}, final best = {best_y_history[-1]:.4f}, improvement = {best_y_history[-1]-best_y_history[0]:.4f}')

print('\nPlot 5: Final BO surrogate')
mu_argmax = int(np.argmax(mu_final))
true_argmax = int(np.argmax(y_grid_true))
print(f'  surrogate argmax x = {float(x_grid[mu_argmax]):.4f}, mu = {mu_final[mu_argmax]:.4f}')
print(f'  true argmax x     = {float(x_grid[true_argmax]):.4f}, true = {y_grid_true[true_argmax]:.4f}')
print(f'  distance between surrogate and true argmax = {abs(float(x_grid[mu_argmax]) - float(x_grid[true_argmax])):.4f}')

print('\nPlot 6: Acquisition (UCB)')
ucb_argmax = int(np.argmax(ucb_final))
print(f'  UCB argmax x = {float(x_grid[ucb_argmax]):.4f}, UCB = {ucb_final[ucb_argmax]:.4f}')

# BO sample best
best_sample_idx = int(np.argmax(y_bo))
print(f'\nBO samples: best observed y = {y_bo[best_sample_idx]:.4f} at x = {float(X_bo[best_sample_idx,0]):.4f}')
