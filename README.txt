
# ML Models Package - 20251028_161740

## Models Included

### Attack Label Classification Models
1. **Logistic Regression** - logreg_attack_label_20251028_161740.pkl
   - Baseline model for binary classification
   - Accuracy: ~68.3%

2. **Decision Tree (Default)** - decision_tree_attack_label_20251028_161740.pkl
   - Default hyperparameters
   - Accuracy: ~94.0%

3. **Decision Tree (Tuned)** - decision_tree_best_attack_label_20251028_161740.pkl
   - Best params: criterion='entropy', max_depth=15, min_samples_leaf=4, min_samples_split=10
   - Accuracy: ~94.0%

4. **Random Forest (Default)** - random_forest_attack_label_20251028_161740.pkl
   - Default hyperparameters
   - Accuracy: ~94.0%

5. **Random Forest (Tuned)** - random_forest_best_attack_label_20251028_161740.pkl
   - Best params: max_depth=10, n_estimators=100
   - Accuracy: ~94.0%

### Attack Type Classification Models
1. **Decision Tree (Default)** - decision_tree_attack_type_20251028_161740.pkl
   - Accuracy: ~68.9%

2. **Decision Tree (Tuned)** - decision_tree_best_attack_type_20251028_161740.pkl
   - Best params: criterion='gini', max_depth=None, min_samples_leaf=1, min_samples_split=10
   - Accuracy: ~68.7%

3. **Random Forest (Default)** - random_forest_attack_type_20251028_161740.pkl
   - Accuracy: ~60.5%

4. **Random Forest (Tuned)** - random_forest_best_attack_type_20251028_161740.pkl
   - Best params: max_depth=10, n_estimators=300
   - Accuracy: ~66.7%

### Preprocessing Objects
- **SMOTE** - smote_20251028_161740.pkl
  - Used for handling class imbalance
  
- **Label Encoder** - label_encoder_20251028_161740.pkl
  - Used for encoding attack labels

## How to Load Models
```python
import joblib

# Load a model
model = joblib.load('logreg_attack_label_20251028_161740.pkl')

# Load SMOTE
smote = joblib.load('smote_20251028_161740.pkl')

# Load Label Encoder
le = joblib.load('label_encoder_20251028_161740.pkl')

# Make predictions
predictions = model.predict(X_test)
```

## Dataset Information
- Dataset: Edge-IIoTset Cyber Security Dataset
- Total Records: 157,800
- Features: 14 (after preprocessing)
- Classes: 
  - Attack Label: Binary (0: Normal, 1: Attack)
  - Attack Type: 15 classes

## Best Performing Models
- **Attack Label Detection**: Random Forest (Tuned) - 94.0% accuracy
- **Attack Type Classification**: Decision Tree (Default) - 68.9% accuracy

Generated on: 2025-10-28 16:20:12
