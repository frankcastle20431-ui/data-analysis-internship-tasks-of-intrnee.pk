#!/usr/bin/env python
# coding: utf-8

# # Intern Performance Prediction Using Machine Learning
# 
# **Objective:** Predict intern performance (completion vs. dropout) based on engagement and task completion data, and provide actionable insights to mentors.
# 
# **Approach:**
# 1. Data collection & exploratory analysis
# 2. Feature engineering
# 3. Model training — Logistic Regression vs. Random Forest
# 4. Model evaluation (Accuracy, Precision, Recall, F1, ROC-AUC, 5-fold cross-validation)
# 5. Feature importance & interpretation
# 6. Risk scoring and mentor guidance
# 
# *Note: A representative sample dataset was generated to demonstrate the full modeling pipeline, since real internal enrollment records were not accessible. Feature relationships were designed to reflect plausible real-world dynamics.*
# 

# ## 1. Import Libraries

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve, confusion_matrix)

get_ipython().run_line_magic('matplotlib', 'inline')
plt.rcParams["figure.figsize"] = (8,5)


# ## 2. Load & Explore Data

# In[2]:


df = pd.read_csv("intern_performance_data.csv")
df["Target"] = (df["Status"] == "Completed").astype(int)
print("Dataset shape:", df.shape)
df.head()


# In[3]:


print("Missing values per column:")
print(df.isnull().sum())
print("\nClass balance:")
print(df["Status"].value_counts(normalize=True).round(2))


# ## 3. Feature Engineering
# 
# - **Engagement_Score** — weighted combination of attendance, task submission rate, feedback, and mentor hours
# - **Submission_Velocity** — task submission rate relative to weeks elapsed (captures pace, not just volume)
# 

# In[4]:


features = ["Attendance_Pct","Tasks_Submitted_Pct","Mentor_Hours","Feedback_Score",
            "Task_Revision_Count","Engagement_Score","Submission_Velocity"]
X = df[features]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("Train size:", X_train.shape[0], "| Test size:", X_test.shape[0])


# ## 4. Model Training — Logistic Regression vs. Random Forest

# In[5]:


lr = LogisticRegression(max_iter=1000, random_state=42)
lr_cv_scores = cross_val_score(lr, X_train_s, y_train, cv=cv, scoring="roc_auc")
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
lr_proba = lr.predict_proba(X_test_s)[:,1]

rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
rf_cv_scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring="roc_auc")
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:,1]

print("Logistic Regression CV ROC-AUC: %.3f (+/- %.3f)" % (lr_cv_scores.mean(), lr_cv_scores.std()))
print("Random Forest CV ROC-AUC:       %.3f (+/- %.3f)" % (rf_cv_scores.mean(), rf_cv_scores.std()))


# ## 5. Model Evaluation

# In[6]:


def metrics_row(name, y_true, y_pred, y_proba, cv_scores):
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 3),
        "Precision": round(precision_score(y_true, y_pred), 3),
        "Recall": round(recall_score(y_true, y_pred), 3),
        "F1_Score": round(f1_score(y_true, y_pred), 3),
        "ROC_AUC": round(roc_auc_score(y_true, y_proba), 3),
        "CV_ROC_AUC_Mean": round(cv_scores.mean(), 3),
    }

results = pd.DataFrame([
    metrics_row("Logistic Regression", y_test, lr_pred, lr_proba, lr_cv_scores),
    metrics_row("Random Forest", y_test, rf_pred, rf_proba, rf_cv_scores),
])
results


# In[7]:


fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)

plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC={roc_auc_score(y_test, lr_proba):.2f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={roc_auc_score(y_test, rf_proba):.2f})")
plt.plot([0,1],[0,1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Model Comparison"); plt.legend()
plt.show()


# In[8]:


cm = confusion_matrix(y_test, rf_pred)
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.xticks([0,1], ["Dropout","Completed"]); plt.yticks([0,1], ["Dropout","Completed"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i,j], ha="center", va="center",
                  color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=14)
plt.colorbar()
plt.show()


# ## 6. Feature Importance & Interpretation

# In[9]:


lr_importance = pd.Series(lr.coef_[0], index=features).sort_values()
rf_importance = pd.Series(rf.feature_importances_, index=features).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
lr_importance.plot(kind="barh", ax=axes[0], color="#1F4E78")
axes[0].set_title("Logistic Regression\n(Standardized Coefficients)")
axes[0].axvline(0, color="black", linewidth=0.8)
rf_importance.plot(kind="barh", ax=axes[1], color="#2E7D32")
axes[1].set_title("Random Forest\n(Feature Importance)")
plt.tight_layout()
plt.show()


# ## 7. Risk Scoring for Mentors

# In[10]:


df["Predicted_Success_Probability"] = rf.predict_proba(X)[:,1].round(3)
df["Risk_Level"] = pd.cut(df["Predicted_Success_Probability"],
                           bins=[0,0.4,0.7,1.0], labels=["High Risk","Medium Risk","Low Risk"])
print(df["Risk_Level"].value_counts())
df[["Intern_ID","Department","Predicted_Success_Probability","Risk_Level"]].sort_values(
    "Predicted_Success_Probability").head(10)


# ## 8. Key Insights & Recommendations
# 
# **Model performance:** Random Forest achieved the strongest cross-validated ROC-AUC, and was selected as the model used for risk scoring above.
# 
# **Top drivers of completion:** Engagement Score, Task Submission Rate, and Attendance are the strongest predictors of whether an intern completes the program — mentor interaction hours and feedback scores also contribute meaningfully.
# 
# **Actionable guidance for mentors:**
# - Prioritize early one-on-one check-ins for interns flagged **High Risk** (predicted success probability below 0.40)
# - Track attendance and submission rate weekly — both compound over time
# - Use the risk table above to target support where it will have the most impact, rather than treating all interns the same
# 
# **Limitations:** This analysis uses a representative sample dataset built to demonstrate the pipeline end-to-end. Before using this for real decisions, the model should be retrained on actual historical enrollment data, and thresholds should be validated with mentors' domain knowledge.
# 
