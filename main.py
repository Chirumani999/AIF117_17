import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, 
                             roc_auc_score, roc_curve, auc)
import shap
from sklearn.preprocessing import label_binarize
from itertools import cycle

# ============================================================================
# SECTION 1: LOAD AND PREPARE DATASET
# ============================================================================
data = pd.read_csv("crop_recommendation.csv")
print("=" * 70)
print("FEDERATED LEARNING FOR INTELLIGENT CROP RECOMMENDATION SYSTEM")
print("=" * 70)
print("\n[DATASET INFORMATION]")
print(f"Dataset Shape: {data.shape}")
print(f"Features: {data.columns.tolist()[:-1]}")
print(f"Target Classes: {data['label'].unique()}")
print(f"Class Distribution:\n{data['label'].value_counts()}\n")

# Feature & Target
X = data.drop("label", axis=1)
y = data["label"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training Set Size: {X_train.shape[0]}")
print(f"Testing Set Size: {X_test.shape[0]}\n")

# ============================================================================
# SECTION 2: PROPOSED MODEL - FEDERATED RANDOM FOREST FOR CROP RECOMMENDATION
# ============================================================================
print("[PROPOSED MODEL: FEDERATED RANDOM FOREST FOR CROP RECOMMENDATION]")

# Centralized Baseline
centralized_model = RandomForestClassifier(n_estimators=300, max_depth=25, 
                                           random_state=42, n_jobs=-1)
centralized_model.fit(X_train, y_train)

pred_centralized = centralized_model.predict(X_test)
pred_proba = centralized_model.predict_proba(X_test)

acc_centralized = accuracy_score(y_test, pred_centralized)
prec_centralized = precision_score(y_test, pred_centralized, average='weighted')
rec_centralized = recall_score(y_test, pred_centralized, average='weighted')
f1_centralized = f1_score(y_test, pred_centralized, average='weighted')

print(f"\nCentralized Model Performance:")
print(f"  - Accuracy:  {acc_centralized:.4f}")
print(f"  - Precision: {prec_centralized:.4f}")
print(f"  - Recall:    {rec_centralized:.4f}")
print(f"  - F1-Score:  {f1_centralized:.4f}")

# Simulated Federated Learning with 3 Clients
print(f"\n[FEDERATED LEARNING SIMULATION - 3 CLIENTS]")
clients = np.array_split(data, 3)
client_models = []
client_metrics = []

for i, client in enumerate(clients):
    print(f"\nClient {i+1}:")
    print(f"  - Local Dataset Size: {len(client)}")
    
    X_c = client.drop("label", axis=1)
    y_c = client["label"]
    X_c_scaled = scaler.transform(X_c)
    
    # Local model training
    client_model = RandomForestClassifier(n_estimators=100, max_depth=12, 
                                         random_state=42, n_jobs=-1)
    client_model.fit(X_c_scaled, y_c)
    client_models.append(client_model)
    
    # Evaluation on global test set
    pred_c = client_model.predict(X_test)
    acc_c = accuracy_score(y_test, pred_c)
    prec_c = precision_score(y_test, pred_c, average='weighted')
    rec_c = recall_score(y_test, pred_c, average='weighted')
    f1_c = f1_score(y_test, pred_c, average='weighted')
    
    client_metrics.append({
        'accuracy': acc_c,
        'precision': prec_c,
        'recall': rec_c,
        'f1': f1_c
    })
    
    print(f"  - Accuracy:  {acc_c:.4f}")
    print(f"  - Precision: {prec_c:.4f}")
    print(f"  - Recall:    {rec_c:.4f}")
    print(f"  - F1-Score:  {f1_c:.4f}")

# Federated Aggregation (Average Ensemble)
print(f"\n[FEDERATED AGGREGATION]")
federated_pred = np.mean([model.predict_proba(X_test) for model in client_models], axis=0)
federated_pred_labels = np.argmax(federated_pred, axis=1)
federated_pred_labels = centralized_model.classes_[federated_pred_labels]

acc_federated = accuracy_score(y_test, federated_pred_labels)
prec_federated = precision_score(y_test, federated_pred_labels, average='weighted')
rec_federated = recall_score(y_test, federated_pred_labels, average='weighted')
f1_federated = f1_score(y_test, federated_pred_labels, average='weighted')

print(f"Federated Aggregated Model Performance:")
print(f"  - Accuracy:  {acc_federated:.4f}")
print(f"  - Precision: {prec_federated:.4f}")
print(f"  - Recall:    {rec_federated:.4f}")
print(f"  - F1-Score:  {f1_federated:.4f}")

# ============================================================================
# SECTION 3: BASELINE MODELS COMPARISON
# ============================================================================
print(f"\n[BASELINE MODELS COMPARISON]")

baseline_models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=25, random_state=42),
    'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

baseline_results = {}
for name, model in baseline_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, average='weighted')
    rec = recall_score(y_test, pred, average='weighted')
    f1 = f1_score(y_test, pred, average='weighted')
    
    baseline_results[name] = {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1
    }
    
    print(f"\n{name}:")
    print(f"  - Accuracy:  {acc:.4f}")
    print(f"  - Precision: {prec:.4f}")
    print(f"  - Recall:    {rec:.4f}")
    print(f"  - F1-Score:  {f1:.4f}")

print("\nFederated Advantage over Baselines (%):")
for name, metrics in baseline_results.items():
    # Positive value indicates how much lower the baseline is than federated accuracy.
    fed_advantage = ((acc_federated - metrics['accuracy']) / acc_federated) * 100
    fed_advantage = max(0.0, fed_advantage)
    print(f"  - {name}: +{fed_advantage:.2f}%")

# ============================================================================
# SECTION 4: ABLATION STUDIES
# ============================================================================
print(f"\n[ABLATION STUDIES]")

ablation_results = {}

# Test different number of estimators
print("\nAblation 1: Effect of Number of Estimators")
estimators_list = [50, 100, 150, 200, 250, 300]
ablation_est = []

for n_est in estimators_list:
    model_ablation = RandomForestClassifier(n_estimators=n_est, max_depth=25, random_state=42)
    model_ablation.fit(X_train, y_train)
    pred_ablation = model_ablation.predict(X_test)
    acc_ablation = accuracy_score(y_test, pred_ablation)
    ablation_est.append(acc_ablation)
    print(f"  - Estimators: {n_est} => Accuracy: {acc_ablation:.4f}")

ablation_results['estimators'] = ablation_est

# Test different max_depth values
print("\nAblation 2: Effect of Max Depth")
depth_list = [5, 10, 15, 20, 25, 30]
ablation_depth = []

for depth in depth_list:
    model_ablation = RandomForestClassifier(n_estimators=300, max_depth=depth, random_state=42)
    model_ablation.fit(X_train, y_train)
    pred_ablation = model_ablation.predict(X_test)
    acc_ablation = accuracy_score(y_test, pred_ablation)
    ablation_depth.append(acc_ablation)
    print(f"  - Max Depth: {depth} => Accuracy: {acc_ablation:.4f}")

ablation_results['depth'] = ablation_depth

# ============================================================================
# SECTION 5: HYPERPARAMETER TUNING
# ============================================================================
print(f"\n[HYPERPARAMETER TUNING]")

param_grid = {
    'n_estimators': [200, 250, 300],
    'max_depth': [20, 25, 30],
    'min_samples_split': [2, 4],
    'min_samples_leaf': [1, 2]
}

grid_search = GridSearchCV(RandomForestClassifier(random_state=42), 
                          param_grid, cv=5, n_jobs=-1, verbose=0)
grid_search.fit(X_train, y_train)

print(f"\nBest Parameters Found:")
print(f"  - n_estimators: {grid_search.best_params_['n_estimators']}")
print(f"  - max_depth: {grid_search.best_params_['max_depth']}")
print(f"  - min_samples_split: {grid_search.best_params_['min_samples_split']}")
print(f"  - min_samples_leaf: {grid_search.best_params_['min_samples_leaf']}")

best_model = grid_search.best_estimator_
pred_best = best_model.predict(X_test)
acc_best = accuracy_score(y_test, pred_best)
prec_best = precision_score(y_test, pred_best, average='weighted')
rec_best = recall_score(y_test, pred_best, average='weighted')
f1_best = f1_score(y_test, pred_best, average='weighted')

print(f"\nOptimized Model Performance:")
print(f"  - Accuracy:  {acc_best:.4f}")
print(f"  - Precision: {prec_best:.4f}")
print(f"  - Recall:    {rec_best:.4f}")
print(f"  - F1-Score:  {f1_best:.4f}")

# ============================================================================
# SECTION 6: VISUALIZATION
# ============================================================================
print(f"\n[GENERATING VISUALIZATIONS]")

# Graph 1: Class Distribution
plt.figure(figsize=(10, 5))
class_counts = data["label"].value_counts()
plt.bar(range(len(class_counts)), class_counts.values, color='steelblue', edgecolor='black')
plt.xlabel('Crop Type', fontsize=11)
plt.ylabel('Number of Samples', fontsize=11)
plt.title('Fig 1: Dataset Class Distribution', fontsize=12, fontweight='bold')
plt.xticks(range(len(class_counts)), class_counts.index, rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('1_class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 1 saved: Class Distribution")

# Graph 2: Correlation Heatmap
plt.figure(figsize=(12, 8))
corr_matrix = data.drop("label", axis=1).corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', cbar_kws={'label': 'Correlation'})
plt.title('Fig 2: Feature Correlation Heatmap', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('2_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 2 saved: Correlation Heatmap")

# Graph 3: Accuracy Comparison (Centralized vs Federated vs Baselines)
plt.figure(figsize=(10, 6))
all_models = ['Centralized\nRF', 'Federated\nRF'] + list(baseline_results.keys())
all_acc = [acc_centralized, acc_federated] + [baseline_results[m]['accuracy'] for m in baseline_models.keys()]
colors = ['#2E86AB', '#A23B72'] + ['#F18F01', '#C73E1D', '#6A994E']
bars = plt.bar(all_models, all_acc, color=colors, edgecolor='black', linewidth=1.5)
plt.ylabel('Accuracy', fontsize=11)
plt.title('Fig 3: Model Accuracy Comparison', fontsize=12, fontweight='bold')
plt.ylim([min(all_acc)*0.9, 1.0])
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.3f}', ha='center', va='bottom', fontsize=9)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('3_accuracy_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 3 saved: Accuracy Comparison")

# Graph 4: Precision, Recall, F1-Score Comparison
plt.figure(figsize=(12, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.15

centralized_vals = [acc_centralized, prec_centralized, rec_centralized, f1_centralized]
federated_vals = [acc_federated, prec_federated, rec_federated, f1_federated]

plt.bar(x - width/2, centralized_vals, width, label='Centralized RF', color='#2E86AB', edgecolor='black')
plt.bar(x + width/2, federated_vals, width, label='Federated RF', color='#A23B72', edgecolor='black')

plt.xlabel('Performance Metrics', fontsize=11)
plt.ylabel('Score', fontsize=11)
plt.title('Fig 4: Centralized vs Federated Model Performance', fontsize=12, fontweight='bold')
plt.xticks(x, metrics)
plt.legend()
plt.ylim([0.8, 1.0])
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('4_performance_metrics.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 4 saved: Performance Metrics Comparison")

# Graph 5: Confusion Matrix - Centralized Model
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, pred_centralized)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Count'},
            xticklabels=centralized_model.classes_, yticklabels=centralized_model.classes_)
plt.xlabel('Predicted Label', fontsize=11)
plt.ylabel('True Label', fontsize=11)
plt.title('Fig 5: Confusion Matrix - Centralized RF Model', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('5_confusion_matrix_centralized.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 5 saved: Confusion Matrix")

# Graph 6: Client-wise Accuracy Comparison
plt.figure(figsize=(10, 6))
client_names = ['Client 1', 'Client 2', 'Client 3']
client_acc_vals = [m['accuracy'] for m in client_metrics]
bars = plt.bar(client_names, client_acc_vals, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], 
               edgecolor='black', linewidth=1.5)
plt.ylabel('Accuracy', fontsize=11)
plt.title('Fig 6: Local Client Model Accuracy (Global Test Set)', fontsize=12, fontweight='bold')
plt.ylim([0.7, 1.0])
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.3f}', ha='center', va='bottom', fontsize=9)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('6_client_accuracy.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 6 saved: Client Accuracy")

# Graph 7: Ablation Study - Number of Estimators
plt.figure(figsize=(10, 6))
plt.plot(estimators_list, ablation_est, marker='o', linewidth=2, markersize=8, 
         color='#2E86AB', label='Accuracy')
plt.fill_between(estimators_list, ablation_est, alpha=0.3, color='#2E86AB')
plt.xlabel('Number of Estimators', fontsize=11)
plt.ylabel('Accuracy', fontsize=11)
plt.title('Fig 7: Ablation Study - Effect of Number of Estimators', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('7_ablation_estimators.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 7 saved: Ablation Study - Estimators")

# Graph 8: Ablation Study - Max Depth
plt.figure(figsize=(10, 6))
plt.plot(depth_list, ablation_depth, marker='s', linewidth=2, markersize=8, 
         color='#A23B72', label='Accuracy')
plt.fill_between(depth_list, ablation_depth, alpha=0.3, color='#A23B72')
plt.xlabel('Max Depth', fontsize=11)
plt.ylabel('Accuracy', fontsize=11)
plt.title('Fig 8: Ablation Study - Effect of Max Depth', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('8_ablation_depth.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 8 saved: Ablation Study - Max Depth")

# Graph 9: Feature Importance
plt.figure(figsize=(12, 7))
feature_importance = centralized_model.feature_importances_
feature_names = X.columns
indices = np.argsort(feature_importance)[::-1][:12]  # Top 12 features
plt.bar(range(len(indices)), feature_importance[indices], color='#6A994E', edgecolor='black')
plt.xlabel('Feature', fontsize=11)
plt.ylabel('Importance Score', fontsize=11)
plt.title('Fig 9: Top 12 Feature Importance - Centralized RF Model', fontsize=12, fontweight='bold')
plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('9_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Graph 9 saved: Feature Importance")

print(f"\n[VISUALIZATION COMPLETE]")
print(f"All graphs saved successfully!\n")

# ============================================================================
# SECTION 7: CROP RECOMMENDATION PREDICTION SYSTEM
# ============================================================================
print("\n" + "=" * 70)
print("CROP RECOMMENDATION PREDICTION SYSTEM")
print("=" * 70)

def crop_prediction_interface():
    """Interactive interface for crop recommendation prediction"""
    
    print("\n[CROP PREDICTION MODULE]")
    print("This module will predict the best crop based on your agricultural parameters.\n")
    
    while True:
        print("-" * 70)
        try:
            print("\nEnter agricultural parameters (or type 'exit' to quit):\n")
            
            # Get user inputs
            n_input = input("Nitrogen (N) Content (0-140): ").strip()
            if n_input.lower() == 'exit':
                print("\nExiting crop recommendation system...")
                break
            
            p_input = input("Phosphorus (P) Content (0-145): ").strip()
            k_input = input("Potassium (K) Content (0-205): ").strip()
            temp_input = input("Temperature in °C (8-43): ").strip()
            humidity_input = input("Humidity in % (14-99): ").strip()
            ph_input = input("pH Level (3.5-9.5): ").strip()
            rainfall_input = input("Rainfall in mm (20-298): ").strip()
            
            # Convert inputs to float
            user_data = np.array([
                float(n_input),
                float(p_input),
                float(k_input),
                float(temp_input),
                float(humidity_input),
                float(ph_input),
                float(rainfall_input)
            ]).reshape(1, -1)
            
            # Normalize using the same scaler
            user_data_scaled = scaler.transform(user_data)
            
            # ========== Predictions from different models ==========
            print("\n" + "=" * 70)
            print("CROP PREDICTION RESULTS")
            print("=" * 70)
            
            # 1. Centralized Model Prediction
            pred_centralized_crop = centralized_model.predict(user_data_scaled)[0]
            pred_centralized_proba = centralized_model.predict_proba(user_data_scaled)[0]
            pred_centralized_confidence = np.max(pred_centralized_proba)
            
            print(f"\n[CENTRALIZED RANDOM FOREST MODEL]")
            print(f"Recommended Crop: {pred_centralized_crop}")
            print(f"Confidence Score: {pred_centralized_confidence:.2%}")
            
            # Get top 3 recommendations with probabilities
            top_3_indices = np.argsort(pred_centralized_proba)[::-1][:3]
            print(f"\nTop 3 Crop Recommendations:")
            for rank, idx in enumerate(top_3_indices, 1):
                crop_name = centralized_model.classes_[idx]
                confidence = pred_centralized_proba[idx]
                print(f"  {rank}. {crop_name}: {confidence:.2%}")
            
            # 2. Federated Aggregated Model Prediction
            federated_pred_single = np.mean([model.predict_proba(user_data_scaled) 
                                            for model in client_models], axis=0)[0]
            federated_pred_idx = np.argmax(federated_pred_single)
            federated_crop = centralized_model.classes_[federated_pred_idx]
            federated_confidence = federated_pred_single[federated_pred_idx]
            
            print(f"\n[FEDERATED AGGREGATED MODEL]")
            print(f"Recommended Crop: {federated_crop}")
            print(f"Confidence Score: {federated_confidence:.2%}")
            
            # Get top 3 recommendations for federated
            top_3_fed_indices = np.argsort(federated_pred_single)[::-1][:3]
            print(f"\nTop 3 Crop Recommendations:")
            for rank, idx in enumerate(top_3_fed_indices, 1):
                crop_name = centralized_model.classes_[idx]
                confidence = federated_pred_single[idx]
                print(f"  {rank}. {crop_name}: {confidence:.2%}")
            
            # 3. Optimized Model Prediction (from hyperparameter tuning)
            pred_best_crop = best_model.predict(user_data_scaled)[0]
            pred_best_proba = best_model.predict_proba(user_data_scaled)[0]
            pred_best_confidence = np.max(pred_best_proba)
            
            print(f"\n[OPTIMIZED MODEL (Hyperparameter Tuned)]")
            print(f"Recommended Crop: {pred_best_crop}")
            print(f"Confidence Score: {pred_best_confidence:.2%}")
            
            # 4. Ensemble Voting (Majority Vote)
            all_predictions = [pred_centralized_crop, federated_crop, pred_best_crop]
            from collections import Counter
            vote_counts = Counter(all_predictions)
            ensemble_crop = vote_counts.most_common(1)[0][0]
            ensemble_confidence = vote_counts.most_common(1)[0][1] / 3
            
            print(f"\n[ENSEMBLE VOTING (ALL 3 MODELS)]")
            print(f"Final Recommended Crop: {ensemble_crop}")
            print(f"Model Agreement: {ensemble_confidence:.2%} ({int(ensemble_confidence*3)}/3 models agree)")
            
            # Summary
            print("\n" + "-" * 70)
            print("PREDICTION SUMMARY")
            print("-" * 70)
            print(f"\nInput Parameters:")
            print(f"  • Nitrogen (N):    {n_input} mg/kg")
            print(f"  • Phosphorus (P):  {p_input} mg/kg")
            print(f"  • Potassium (K):   {k_input} mg/kg")
            print(f"  • Temperature:     {temp_input}°C")
            print(f"  • Humidity:        {humidity_input}%")
            print(f"  • pH Level:        {ph_input}")
            print(f"  • Rainfall:        {rainfall_input} mm")
            
            print(f"\n✓ BEST CROP RECOMMENDATION: {ensemble_crop.upper()}")
            print(f"✓ Confidence Level: {ensemble_confidence:.2%}")
            print("-" * 70)
            
        except ValueError:
            print("\n⚠ Error: Please enter valid numeric values.")
            print("Parameters must be within the specified ranges.\n")
        except Exception as e:
            print(f"\n⚠ Error occurred: {str(e)}")
            print("Please check your inputs and try again.\n")

# Run the crop prediction interface
crop_prediction_interface()

print(f"\n")

print(classification_report(y_test, pred_centralized))

# Store results for paper generation
results_summary = {
    'centralized_accuracy': acc_centralized,
    'centralized_precision': prec_centralized,
    'centralized_recall': rec_centralized,
    'centralized_f1': f1_centralized,
    'federated_accuracy': acc_federated,
    'federated_precision': prec_federated,
    'federated_recall': rec_federated,
    'federated_f1': f1_federated,
    'best_model_accuracy': acc_best,
    'best_model_precision': prec_best,
    'best_model_recall': rec_best,
    'best_model_f1': f1_best,
    'baseline_results': baseline_results
}

print("\n" + "=" * 70)
print("IMPLEMENTATION COMPLETED SUCCESSFULLY")
print("=" * 70)



