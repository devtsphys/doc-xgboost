# XGBoost Python Reference Card

**Version**: XGBoost 2.x  
**Author**: Quick Reference Guide  
**Last Updated**: February 2026

-----

## Table of Contents

1. [Installation & Import](#installation--import)
1. [Core Classes](#core-classes)
1. [Training Methods](#training-methods)
1. [Prediction Methods](#prediction-methods)
1. [Model Persistence](#model-persistence)
1. [Feature Importance](#feature-importance)
1. [Key Parameters](#key-parameters)
1. [Scikit-learn API](#scikit-learn-api)
1. [Cross-Validation](#cross-validation)
1. [Callbacks](#callbacks)
1. [Plotting Functions](#plotting-functions)
1. [DMatrix Operations](#dmatrix-operations)
1. [Advanced Techniques](#advanced-techniques)
1. [Common Workflows](#common-workflows)

-----

## Installation & Import

```python
# Installation
pip install xgboost

# Basic import
import xgboost as xgb
from xgboost import XGBClassifier, XGBRegressor, XGBRanker

# Additional imports for sklearn integration
from sklearn.model_selection import train_test_split, GridSearchCV
```

-----

## Core Classes

### DMatrix

Primary data structure for XGBoost (optimized for performance)

```python
# Create DMatrix from numpy array
dtrain = xgb.DMatrix(data=X_train, label=y_train)

# From pandas DataFrame
dtrain = xgb.DMatrix(data=df[features], label=df['target'])

# With weights
dtrain = xgb.DMatrix(data=X, label=y, weight=sample_weights)

# With feature names
dtrain = xgb.DMatrix(data=X, label=y, feature_names=col_names)

# With missing values
dtrain = xgb.DMatrix(data=X, label=y, missing=np.nan)

# Enable categorical features (XGBoost 1.6+)
dtrain = xgb.DMatrix(data=X, label=y, enable_categorical=True)
```

### Booster

Core training object

```python
# Train a booster
booster = xgb.train(params, dtrain, num_boost_round=100)

# Get feature names
feature_names = booster.feature_names

# Get feature types
feature_types = booster.feature_types
```

-----

## Training Methods

### xgb.train()

Core training function

```python
# Basic training
params = {
    'objective': 'binary:logistic',
    'max_depth': 6,
    'eta': 0.3,
    'eval_metric': 'logloss'
}
booster = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=100,
    evals=[(dtrain, 'train'), (dtest, 'test')],
    early_stopping_rounds=10,
    verbose_eval=True
)

# With custom evaluation metric
def custom_metric(preds, dtrain):
    labels = dtrain.get_label()
    error = np.mean(np.abs(preds - labels))
    return 'custom_mae', error

booster = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=100,
    custom_metric=custom_metric
)

# With callbacks
booster = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=100,
    callbacks=[
        xgb.callback.EarlyStopping(rounds=10),
        xgb.callback.EvaluationMonitor(period=5)
    ]
)
```

-----

## Prediction Methods

### Booster Predictions

```python
# Basic prediction
preds = booster.predict(dtest)

# Predict probabilities (for classification)
preds_proba = booster.predict(dtest)

# Predict raw scores (before sigmoid/softmax)
preds_raw = booster.predict(dtest, output_margin=True)

# Get prediction contributions (SHAP values)
contribs = booster.predict(dtest, pred_contribs=True)

# Get prediction interactions
interactions = booster.predict(dtest, pred_interactions=True)

# Get leaf indices
leaf_indices = booster.predict(dtest, pred_leaf=True)

# Iterate through predictions
for pred in booster.inplace_predict(X_test, iteration_range=(0, 10)):
    print(pred)
```

-----

## Model Persistence

```python
# Save model (JSON format - recommended)
booster.save_model('model.json')

# Save model (binary format)
booster.save_model('model.ubj')

# Save model (deprecated binary format)
booster.save_model('model.bin')

# Load model
loaded_booster = xgb.Booster()
loaded_booster.load_model('model.json')

# Pickle (sklearn API)
import pickle
with open('model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

# Load pickle
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Dump model to text
booster.dump_model('model.txt', with_stats=True)

# Get model dump as list
dump = booster.get_dump(with_stats=True)
```

-----

## Feature Importance

```python
# Get feature importance (weight)
importance = booster.get_score(importance_type='weight')

# Get feature importance (gain)
importance = booster.get_score(importance_type='gain')

# Get feature importance (cover)
importance = booster.get_score(importance_type='cover')

# Get feature importance (total_gain)
importance = booster.get_score(importance_type='total_gain')

# Get feature importance (total_cover)
importance = booster.get_score(importance_type='total_cover')

# Sklearn API
feature_importances = model.feature_importances_

# Plot importance
xgb.plot_importance(booster, importance_type='gain', max_num_features=20)
```

-----

## Key Parameters

### General Parameters

|Parameter                    |Description           |Default  |Values                                      |
|-----------------------------|----------------------|---------|--------------------------------------------|
|`booster`                    |Booster type          |`gbtree` |`gbtree`, `gblinear`, `dart`                |
|`device`                     |Device to use         |`cpu`    |`cpu`, `cuda`, `gpu`                        |
|`nthread`                    |Number of threads     |All cores|Integer                                     |
|`verbosity`                  |Verbosity level       |1        |0 (silent), 1 (warning), 2 (info), 3 (debug)|
|`disable_default_eval_metric`|Disable default metric|0        |0, 1                                        |
|`seed`                       |Random seed           |0        |Integer                                     |

### Tree Booster Parameters

|Parameter                 |Description                           |Default    |Range/Values                                 |
|--------------------------|--------------------------------------|-----------|---------------------------------------------|
|`eta` / `learning_rate`   |Step size shrinkage                   |0.3        |[0, 1]                                       |
|`gamma` / `min_split_loss`|Minimum loss reduction                |0          |[0, ∞]                                       |
|`max_depth`               |Maximum tree depth                    |6          |[0, ∞]                                       |
|`min_child_weight`        |Minimum sum of instance weight        |1          |[0, ∞]                                       |
|`max_delta_step`          |Maximum delta step                    |0          |[0, ∞]                                       |
|`subsample`               |Subsample ratio of training data      |1          |(0, 1]                                       |
|`colsample_bytree`        |Subsample ratio of columns (per tree) |1          |(0, 1]                                       |
|`colsample_bylevel`       |Subsample ratio of columns (per level)|1          |(0, 1]                                       |
|`colsample_bynode`        |Subsample ratio of columns (per split)|1          |(0, 1]                                       |
|`lambda` / `reg_lambda`   |L2 regularization                     |1          |[0, ∞]                                       |
|`alpha` / `reg_alpha`     |L1 regularization                     |0          |[0, ∞]                                       |
|`tree_method`             |Tree construction algorithm           |`auto`     |`auto`, `exact`, `approx`, `hist`, `gpu_hist`|
|`scale_pos_weight`        |Balance of positive/negative weights  |1          |[0, ∞]                                       |
|`max_leaves`              |Maximum number of leaves              |0          |[0, ∞]                                       |
|`max_bin`                 |Maximum number of bins                |256        |Integer                                      |
|`grow_policy`             |Controls tree growth                  |`depthwise`|`depthwise`, `lossguide`                     |

### Learning Task Parameters

|Parameter    |Description       |Values                                                                                                                         |
|-------------|------------------|-------------------------------------------------------------------------------------------------------------------------------|
|`objective`  |Learning objective|`reg:squarederror`, `reg:logistic`, `binary:logistic`, `binary:hinge`, `multi:softmax`, `multi:softprob`, `rank:pairwise`, etc.|
|`eval_metric`|Evaluation metric |`rmse`, `mae`, `logloss`, `error`, `auc`, `aucpr`, `ndcg`, `map`, etc.                                                         |
|`base_score` |Global bias       |0.5                                                                                                                            |

### Command Line Parameters

|Parameter              |Description              |Default|
|-----------------------|-------------------------|-------|
|`num_boost_round`      |Number of boosting rounds|10     |
|`early_stopping_rounds`|Stop if no improvement   |None   |

-----

## Scikit-learn API

### XGBClassifier

```python
from xgboost import XGBClassifier

# Initialize
model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.3,
    objective='binary:logistic',
    random_state=42,
    n_jobs=-1,
    enable_categorical=False
)

# Fit
model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    eval_metric='logloss',
    early_stopping_rounds=10,
    verbose=True
)

# Predict
y_pred = model.predict(X_test)

# Predict probabilities
y_pred_proba = model.predict_proba(X_test)

# Get best iteration
best_iteration = model.best_iteration

# Get best score
best_score = model.best_score

# Get evaluation results
evals_result = model.evals_result()
```

### XGBRegressor

```python
from xgboost import XGBRegressor

# Initialize
model = XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    objective='reg:squarederror',
    random_state=42
)

# Fit with sample weights
model.fit(X_train, y_train, sample_weight=weights)

# Predict
y_pred = model.predict(X_test)
```

### XGBRanker

```python
from xgboost import XGBRanker

# Initialize
model = XGBRanker(
    n_estimators=100,
    objective='rank:pairwise',
    random_state=42
)

# Fit with groups
model.fit(
    X_train, y_train,
    group=group_sizes,  # Size of each query group
    eval_set=[(X_val, y_val)],
    eval_group=[val_group_sizes],
    verbose=True
)

# Predict
scores = model.predict(X_test)
```

### XGBRFClassifier / XGBRFRegressor

Random Forest mode

```python
from xgboost import XGBRFClassifier

model = XGBRFClassifier(
    n_estimators=100,
    subsample=0.8,
    colsample_bynode=0.8,
    random_state=42
)
model.fit(X_train, y_train)
```

-----

## Cross-Validation

```python
# CV with DMatrix
cv_results = xgb.cv(
    params=params,
    dtrain=dtrain,
    num_boost_round=100,
    nfold=5,
    metrics='rmse',
    early_stopping_rounds=10,
    seed=42,
    stratified=True,  # For classification
    shuffle=True,
    verbose_eval=10
)

# Custom folds
from sklearn.model_selection import StratifiedKFold
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = xgb.cv(
    params=params,
    dtrain=dtrain,
    num_boost_round=100,
    folds=folds,
    early_stopping_rounds=10
)

# Get best iteration from CV
best_num_boost_round = cv_results.shape[0]

# Sklearn CV
from sklearn.model_selection import cross_val_score
scores = cross_val_score(
    model, X, y, cv=5, scoring='accuracy'
)
```

-----

## Callbacks

### Built-in Callbacks

```python
# Early stopping
early_stop = xgb.callback.EarlyStopping(
    rounds=10,
    metric_name='rmse',
    data_name='validation',
    maximize=False,
    save_best=True
)

# Evaluation monitor
eval_monitor = xgb.callback.EvaluationMonitor(
    rank=0,
    period=1,
    show_stdv=True
)

# Learning rate scheduler
lr_scheduler = xgb.callback.LearningRateScheduler(
    lambda epoch: 0.3 * (0.9 ** epoch)
)

# Use callbacks
booster = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=100,
    callbacks=[early_stop, eval_monitor, lr_scheduler]
)

# Custom callback
class CustomCallback(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        # Custom logic here
        return False  # Return True to stop training
    
    def before_training(self, model):
        # Initialization logic
        return model
    
    def after_training(self, model):
        # Cleanup logic
        return model
```

-----

## Plotting Functions

```python
import matplotlib.pyplot as plt

# Plot importance
xgb.plot_importance(
    booster,
    importance_type='gain',
    max_num_features=20,
    xlabel='Gain',
    ylabel='Features',
    title='Feature Importance'
)
plt.show()

# Plot tree
xgb.plot_tree(booster, num_trees=0)
plt.show()

# Plot tree with specific features
xgb.plot_tree(
    booster,
    num_trees=0,
    rankdir='LR',  # Left to right
    ax=None
)

# Convert tree to dataframe
from xgboost import to_graphviz
graph = to_graphviz(booster, num_trees=0)
graph.render('tree', format='png')

# Plot training history (sklearn API)
results = model.evals_result()
plt.plot(results['validation_0']['logloss'], label='train')
plt.plot(results['validation_1']['logloss'], label='validation')
plt.legend()
plt.show()
```

-----

## DMatrix Operations

### Complete DMatrix Methods Table

|Method                   |Description                 |Returns|
|-------------------------|----------------------------|-------|
|`get_label()`            |Get labels                  |ndarray|
|`set_label(label)`       |Set labels                  |None   |
|`get_weight()`           |Get instance weights        |ndarray|
|`set_weight(weight)`     |Set instance weights        |None   |
|`get_base_margin()`      |Get base margin             |ndarray|
|`set_base_margin(margin)`|Set base margin             |None   |
|`get_group()`            |Get group sizes (ranking)   |ndarray|
|`set_group(group)`       |Set group sizes             |None   |
|`num_row()`              |Number of rows              |int    |
|`num_col()`              |Number of columns           |int    |
|`slice(rindex)`          |Slice DMatrix by row indices|DMatrix|
|`save_binary(fname)`     |Save to binary file         |None   |

```python
# Example usage
dtrain = xgb.DMatrix(X_train, label=y_train)

# Get properties
labels = dtrain.get_label()
n_rows = dtrain.num_row()
n_cols = dtrain.num_col()

# Set properties
dtrain.set_weight(sample_weights)
dtrain.set_base_margin(base_predictions)

# Slice
dtrain_subset = dtrain.slice([0, 1, 2, 10, 20])

# Save
dtrain.save_binary('dtrain.buffer')

# Load
dtrain_loaded = xgb.DMatrix('dtrain.buffer')
```

-----

## Booster Methods Table

|Method                      |Description                    |Returns  |
|----------------------------|-------------------------------|---------|
|`predict(data, **kwargs)`   |Make predictions               |ndarray  |
|`save_model(fname)`         |Save model to file             |None     |
|`load_model(fname)`         |Load model from file           |None     |
|`dump_model(fout, **kwargs)`|Dump model to text             |None     |
|`get_dump(**kwargs)`        |Get model dump as list         |list     |
|`get_score(**kwargs)`       |Get feature importance scores  |dict     |
|`get_fscore()`              |Get feature importance (weight)|dict     |
|`trees_to_dataframe()`      |Convert model to DataFrame     |DataFrame|
|`set_param(params)`         |Set parameters                 |None     |
|`update(dtrain, **kwargs)`  |Update for one iteration       |None     |
|`boost(dtrain, grad, hess)` |Boost with custom gradients    |None     |
|`eval(data, name)`          |Evaluate on dataset            |str      |
|`eval_set(evals, **kwargs)` |Evaluate on multiple datasets  |str      |
|`attr(key)`                 |Get attribute                  |str      |
|`set_attr(**kwargs)`        |Set attributes                 |None     |
|`attributes()`              |Get all attributes             |dict     |
|`save_raw(raw_format)`      |Save raw bytes                 |bytes    |
|`load_raw(raw_buffer)`      |Load from raw bytes            |None     |

-----

## Advanced Techniques

### 1. Custom Objective Function

```python
def custom_objective(y_true, y_pred):
    """Custom logistic objective"""
    grad = y_pred - y_true
    hess = y_pred * (1 - y_pred)
    return grad, hess

# Train with custom objective
booster = xgb.train(
    params={'tree_method': 'hist'},
    dtrain=dtrain,
    num_boost_round=100,
    obj=custom_objective
)
```

### 2. Custom Evaluation Metric

```python
def custom_eval_metric(y_pred, dtrain):
    """Custom evaluation metric"""
    y_true = dtrain.get_label()
    error = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return 'custom_rmse', error

# Use in training
booster = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=100,
    evals=[(dtest, 'test')],
    custom_metric=custom_eval_metric
)
```

### 3. Monotonic Constraints

```python
# Force features to have monotonic relationships
# 1 = monotonically increasing
# -1 = monotonically decreasing
# 0 = no constraint

params = {
    'objective': 'reg:squarederror',
    'monotone_constraints': '(1,-1,0,1)'  # For 4 features
}

# Or with dictionary (feature_name: constraint)
params = {
    'objective': 'reg:squarederror',
    'monotone_constraints': {
        'age': 1,
        'income': 1,
        'debt': -1
    }
}
```

### 4. Interaction Constraints

```python
# Restrict feature interactions
# Each list defines features allowed to interact

params = {
    'objective': 'reg:squarederror',
    'interaction_constraints': '[[0, 1], [2, 3, 4]]'
}

# Features 0,1 can interact with each other
# Features 2,3,4 can interact with each other
# But features from different groups cannot interact
```

### 5. Feature Weights

```python
# Assign different weights to features for sampling
feature_weights = [1.0, 2.0, 0.5, 1.5]  # Higher = more likely to be selected

dtrain = xgb.DMatrix(
    X_train, 
    label=y_train,
    feature_weights=feature_weights
)
```

### 6. GPU Acceleration

```python
# Use GPU for training
params = {
    'tree_method': 'gpu_hist',  # or 'hist' for CPU
    'device': 'cuda',
    'predictor': 'gpu_predictor'
}

# Sklearn API
model = XGBClassifier(
    tree_method='gpu_hist',
    device='cuda'
)
```

### 7. Quantile Regression

```python
# Predict quantiles instead of mean
params = {
    'objective': 'reg:quantileerror',
    'quantile_alpha': 0.95  # 95th percentile
}

# Sklearn API
model = XGBRegressor(
    objective='reg:quantileerror',
    quantile_alpha=0.75  # 75th percentile
)
```

### 8. DART Booster

```python
# Dropout Additive Regression Trees
params = {
    'booster': 'dart',
    'sample_type': 'uniform',  # or 'weighted'
    'normalize_type': 'tree',  # or 'forest'
    'rate_drop': 0.1,
    'skip_drop': 0.5
}
```

### 9. Handling Imbalanced Data

```python
# Method 1: Scale positive weights
params = {
    'scale_pos_weight': sum(y == 0) / sum(y == 1)
}

# Method 2: Sample weights
dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weights)

# Method 3: Focal loss
params = {
    'objective': 'binary:logitraw',
    'eval_metric': 'logloss'
}

def focal_loss(y_pred, dtrain, alpha=0.25, gamma=2.0):
    y_true = dtrain.get_label()
    p = 1 / (1 + np.exp(-y_pred))
    grad = alpha * (p - y_true) * ((1 - p) ** gamma - gamma * p * (1 - p) ** (gamma - 1) * np.log(p))
    hess = alpha * ((1 - p) ** gamma * p * (1 - p) + gamma * (p - y_true) * ((1 - p) ** (gamma - 1) * (1 - 2 * p)))
    return grad, hess
```

### 10. Feature Engineering with XGBoost

```python
# Extract leaf indices for feature engineering
leaf_indices = booster.predict(dtest, pred_leaf=True)

# Use leaf indices as new features
# Each column represents a tree, value is the leaf index
X_new = np.column_stack([X_test, leaf_indices])

# One-hot encode leaf indices
from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder(sparse_output=False)
leaf_features = encoder.fit_transform(leaf_indices)
```

### 11. Incremental Training

```python
# Train initial model
booster = xgb.train(params, dtrain, num_boost_round=100)

# Continue training on new data
dtrain_new = xgb.DMatrix(X_new, label=y_new)
booster = xgb.train(
    params,
    dtrain_new,
    num_boost_round=50,
    xgb_model=booster  # Continue from previous model
)
```

### 12. External Memory

```python
# For datasets too large for memory
# Create external memory DMatrix
dtrain = xgb.DMatrix('train.svm.txt#dtrain.cache')

# Or from iterator
def data_generator():
    for i in range(10):
        X_chunk, y_chunk = load_chunk(i)
        yield xgb.DMatrix(X_chunk, label=y_chunk)

it = xgb.DataIter(data_generator())
```

-----

## Common Workflows

### Binary Classification Workflow

```python
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create DMatrix
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# Set parameters
params = {
    'objective': 'binary:logistic',
    'max_depth': 6,
    'eta': 0.1,
    'eval_metric': 'logloss',
    'tree_method': 'hist'
}

# Train
booster = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=200,
    evals=[(dtrain, 'train'), (dtest, 'test')],
    early_stopping_rounds=20,
    verbose_eval=10
)

# Predict
y_pred_proba = booster.predict(dtest)
y_pred = (y_pred_proba > 0.5).astype(int)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)
print(f"Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")

# Save model
booster.save_model('xgb_classifier.json')
```

### Multi-class Classification Workflow

```python
# Parameters for multi-class
params = {
    'objective': 'multi:softprob',
    'num_class': 3,
    'max_depth': 6,
    'eta': 0.1,
    'eval_metric': 'mlogloss'
}

# Train
booster = xgb.train(params, dtrain, num_boost_round=100)

# Predict probabilities for all classes
y_pred_proba = booster.predict(dtest)  # Shape: (n_samples, n_classes)

# Get predicted class
y_pred = np.argmax(y_pred_proba, axis=1)
```

### Regression Workflow

```python
# Parameters for regression
params = {
    'objective': 'reg:squarederror',
    'max_depth': 5,
    'eta': 0.05,
    'eval_metric': 'rmse'
}

# Train
booster = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=500,
    evals=[(dtest, 'test')],
    early_stopping_rounds=50
)

# Predict
y_pred = booster.predict(dtest)

# Evaluate
from sklearn.metrics import mean_squared_error, r2_score
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
```

### Hyperparameter Tuning Workflow

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint

# Define parameter distributions
param_distributions = {
    'max_depth': randint(3, 10),
    'learning_rate': uniform(0.01, 0.3),
    'n_estimators': randint(50, 500),
    'subsample': uniform(0.6, 0.4),
    'colsample_bytree': uniform(0.6, 0.4),
    'gamma': uniform(0, 5),
    'reg_alpha': uniform(0, 1),
    'reg_lambda': uniform(0, 1)
}

# Initialize model
xgb_model = XGBClassifier(random_state=42)

# Random search
random_search = RandomizedSearchCV(
    xgb_model,
    param_distributions=param_distributions,
    n_iter=50,
    cv=5,
    scoring='roc_auc',
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Fit
random_search.fit(X_train, y_train)

# Best parameters
print("Best parameters:", random_search.best_params_)
print("Best score:", random_search.best_score_)

# Use best model
best_model = random_search.best_estimator_
```

### Time Series Cross-Validation

```python
from sklearn.model_selection import TimeSeriesSplit

# Create time series splits
tscv = TimeSeriesSplit(n_splits=5)

# Manual cross-validation
scores = []
for train_idx, val_idx in tscv.split(X):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    model = XGBRegressor(n_estimators=100)
    model.fit(X_train, y_train)
    
    score = model.score(X_val, y_val)
    scores.append(score)

print(f"CV Score: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")
```

### Categorical Features Workflow

```python
# Enable categorical feature support
dtrain = xgb.DMatrix(
    X_train,
    label=y_train,
    enable_categorical=True
)

# Ensure categorical columns are 'category' dtype in pandas
df['category_col'] = df['category_col'].astype('category')

# Or use sklearn preprocessing
from sklearn.preprocessing import OrdinalEncoder
encoder = OrdinalEncoder()
X_train_encoded = encoder.fit_transform(X_train)

# Train
params = {
    'objective': 'binary:logistic',
    'tree_method': 'hist',
    'max_cat_to_onehot': 4  # One-hot encode if ≤4 categories
}
booster = xgb.train(params, dtrain, num_boost_round=100)
```

-----

## Performance Tips

### Speed Optimization

```python
# 1. Use histogram-based algorithm
params = {'tree_method': 'hist'}

# 2. Use GPU if available
params = {'tree_method': 'gpu_hist', 'device': 'cuda'}

# 3. Reduce precision
params = {'tree_method': 'hist', 'single_precision_histogram': True}

# 4. Sample data and features
params = {
    'subsample': 0.8,
    'colsample_bytree': 0.8
}

# 5. Use fewer threads for small datasets
params = {'nthread': 4}

# 6. Cache DMatrix
dtrain.save_binary('cache.buffer')
dtrain = xgb.DMatrix('cache.buffer')
```

### Memory Optimization

```python
# 1. Use external memory
dtrain = xgb.DMatrix('data.svm#dtrain.cache')

# 2. Use sparse matrices
from scipy.sparse import csr_matrix
X_sparse = csr_matrix(X)
dtrain = xgb.DMatrix(X_sparse, label=y)

# 3. Reduce max_bin
params = {'max_bin': 128}  # Default is 256

# 4. Use float32 instead of float64
X = X.astype(np.float32)
```

-----

## Debugging Tips

```python
# 1. Check feature importance
importance = booster.get_score(importance_type='gain')
print(sorted(importance.items(), key=lambda x: x[1], reverse=True))

# 2. Inspect tree structure
dump = booster.get_dump(dump_format='json')
print(dump[0])  # First tree

# 3. Plot learning curves
results = model.evals_result()
epochs = len(results['validation_0']['rmse'])
x_axis = range(0, epochs)
plt.plot(x_axis, results['validation_0']['rmse'], label='Train')
plt.plot(x_axis, results['validation_1']['rmse'], label='Test')
plt.legend()
plt.ylabel('RMSE')
plt.title('XGBoost RMSE')
plt.show()

# 4. Check for overfitting
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"Train: {train_score:.4f}, Test: {test_score:.4f}")

# 5. Validate predictions
print(f"Prediction range: [{y_pred.min():.2f}, {y_pred.max():.2f}]")
print(f"Actual range: [{y_test.min():.2f}, {y_test.max():.2f}]")
```

-----

## Quick Reference: Objectives & Metrics

### Regression Objectives

- `reg:squarederror` - Squared loss (L2)
- `reg:squaredlogerror` - Squared log loss
- `reg:logistic` - Logistic regression for probability
- `reg:pseudohubererror` - Pseudo-Huber loss (robust to outliers)
- `reg:absoluteerror` - Absolute loss (L1)
- `reg:quantileerror` - Quantile regression

### Classification Objectives

- `binary:logistic` - Binary classification (probability)
- `binary:logitraw` - Binary classification (raw scores)
- `binary:hinge` - Binary classification (hinge loss)
- `multi:softmax` - Multi-class classification (class)
- `multi:softprob` - Multi-class classification (probability)

### Ranking Objectives

- `rank:pairwise` - Pairwise ranking
- `rank:ndcg` - NDCG ranking
- `rank:map` - MAP ranking

### Evaluation Metrics

- Regression: `rmse`, `rmsle`, `mae`, `mape`, `mphe`
- Classification: `error`, `logloss`, `mlogloss`, `auc`, `aucpr`
- Ranking: `ndcg`, `map`, `ndcg@n`, `map@n`

-----

## Quick Reference: Import Statements

```python
# Core
import xgboost as xgb

# Sklearn API
from xgboost import XGBClassifier, XGBRegressor, XGBRanker
from xgboost import XGBRFClassifier, XGBRFRegressor

# Plotting
from xgboost import plot_importance, plot_tree

# Callbacks
from xgboost.callback import EarlyStopping, EvaluationMonitor

# Sklearn integration
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error

# Data handling
import numpy as np
import pandas as pd
```

-----

## Version-Specific Features

### XGBoost 2.0+

- Native categorical feature support
- Improved GPU support
- Federated learning support
- Multi-target regression
- Vector leaf output

### XGBoost 1.7+

- Device parameter (`device='cuda'`)
- Improved memory efficiency
- Better JSON model format

### XGBoost 1.6+

- Native categorical features (`enable_categorical=True`)
- Scikit-learn 1.0 compatibility

-----

## Resources

- **Documentation**: https://xgboost.readthedocs.io/
- **GitHub**: https://github.com/dmlc/xgboost
- **Paper**: “XGBoost: A Scalable Tree Boosting System” (Chen & Guestrin, 2016)
- **Tutorial**: https://xgboost.readthedocs.io/en/stable/tutorials/

-----

**End of Reference Card**