**GitHub repository:** [https://github.com/amandi-siriwardena/Telco-Customer-Churn-Prediction](https://github.com/amandi-siriwardena/Telco-Customer-Churn-Prediction)

# 1. Introduction

Customer churn, when a customer cancels their subscription, is expensive for telecom providers because winning a new customer costs more than keeping an existing one. This project builds a binary classifier that predicts whether a customer will churn using the public *Telco Customer Churn* dataset (IBM, 2018). Three supervised algorithms, K-Nearest Neighbours (KNN), Logistic Regression (LR) and Random Forest (RF), are implemented with scikit-learn (Pedregosa et al., 2011), tuned, and compared. All work is version-controlled in the public Git repository above.

# 2. Corpus Preparation

## 2.1 Dataset

The corpus has 7,043 customers and 21 attributes: an identifier (`customerID`), demographics (gender, senior citizen, partner, dependents), account information (tenure, contract, paperless billing, payment method, monthly and total charges), nine phone/internet service attributes, and the target `Churn` (Yes/No). Three attributes are numeric; the rest are categorical.

## 2.2 Exploratory Data Analysis (Task 1)

![Figure 1: Class distribution of churn](../results/figures/eda_class_distribution.png){width=40%}

**Imbalance.** Only 26.5% of customers churn (Figure 1) (1,869 vs 5,174). A model predicting "No" for everyone would score 73.5% accuracy, so accuracy is unsuitable as the main metric.

![Figure 2: Churn rate by categorical attribute (dashed line = overall rate)](../results/figures/eda_churn_rate_by_category.png){width=100%}

Key insights (Figures 2 and 3):

* **Contract** is the strongest driver: month-to-month customers churn at 42.7%, against 11.3% (one-year) and 2.8% (two-year).
* **Tenure**: churners' median tenure is 10 months against 38 for loyal customers; churn is 47.4% in the first year and 6.6% after five years.
* **Internet service**: fibre-optic customers churn at 41.9% (DSL 19.0%), despite being the premium product, which suggests price or quality problems.
* **Payment method**: electronic-check payers churn at 45.3%, about three times the rate of automatic payers.
* **Protection add-ons**: internet customers with none of online security, backup, device protection or tech support churn at 56.7%, falling steadily to 5.3% with all four.
* Higher monthly charges, paperless billing, senior citizens and customers without partners or dependents churn more; **gender and phone service show almost no relationship**.
* `TotalCharges` correlates strongly with tenure (r = 0.83), which is a multicollinearity risk for LR.

![Figure 3: Churn rate by tenure group and contract, and by number of protection add-ons](../results/figures/eda_tenure_contract_protection.png){width=100%}

## 2.3 Data Cleaning and Feature Engineering

Data cleaning followed a five-step process:

1. **Irrelevant attributes / duplicates** – `customerID` was dropped. No duplicate IDs exist; 22 rows with identical attributes belong to different customers and were kept.
2. **Structural errors** – `TotalCharges` was stored as text; "No internet service" and "No phone service" were merged into "No"; `SeniorCitizen` (0/1) was converted to Yes/No for consistent encoding.
3. **Outliers** – the 1.5×IQR rule found none, so no rows were removed.
4. **Missing data** – 11 blank `TotalCharges` values all had tenure 0 (customers not yet billed), so they were set to 0 instead of being mean-imputed.
5. **Validation** – assertions confirmed no missing values, valid ranges, and that `TotalCharges` ≈ tenure × monthly charge.

**Feature engineering.** Based on the EDA (Figure 3), `NumProtectionServices` (0–4) counts the four protection/support add-ons, turning four weak binary signals into one ordinal feature, which is useful for distance-based KNN.

## 2.4 Splitting, Encoding and Scaling

The data was split 80/20 into training (5,634) and test (1,409) sets, **stratified** on churn so both keep the 26.5% rate. Categorical attributes were one-hot encoded (binary ones kept as a single column), giving 27 features. Numeric features were z-score standardised; without scaling, `TotalCharges` (0–8,685) would dominate KNN's distance calculation. To prevent **data leakage**, encoding, scaling and oversampling were placed inside scikit-learn pipelines so they are fitted on training folds only (Géron, 2022).

# 3. Solution Methodology (Task 2)

**K-Nearest Neighbours** classifies a customer by majority vote of its *k* nearest training customers under a distance metric. Small *k* overfits noise; large *k* underfits. KNN has no class weighting, so **SMOTENC** oversampling (Chawla et al., 2002) was tested inside the pipeline. Unlike plain SMOTE, it assigns real categories to synthetic customers instead of interpolating one-hot columns, so it is applied before encoding.

**Logistic Regression** models P(churn) = σ(wᵀx + b) with the sigmoid function and learns weights by minimising log-loss. The inverse regularisation strength *C*, the penalty (L1/L2) and class weighting were tuned. Its coefficients give interpretable odds ratios.

**Random Forest** (Breiman, 2001) is a bagging ensemble of CART decision trees, each trained on a bootstrap sample with a random feature subset at each split; majority voting reduces the variance of single deep trees. Tree count, depth, minimum leaf size, features per split and class weighting were tuned.

**Experimental settings.** Each algorithm was run in two settings: (1) a **baseline** with scikit-learn defaults and (2) a **tuned** model from `GridSearchCV` with **stratified 5-fold cross-validation** on the training set, optimising churn-class F1 (Table 1). The hold-out test set was used only once per model.

| Model | Search space | Best parameters |
|---|---|---|
| KNN | k ∈ {1,3,…,51}; uniform/distance weights; Euclidean/Manhattan; SMOTENC on/off (208 combinations) | k = 29, Manhattan, uniform, SMOTENC |
| LR | C ∈ {0.001…100}; L1/L2; class weight none/balanced (36) | C = 0.05, L2, balanced |
| RF | trees {100,300,500}; depth {None,6,10,14}; min leaf {1,5,10}; max features {sqrt,log2}; class weight none/balanced_subsample (144) | 100 trees, depth 10, min leaf 10, log2, balanced_subsample |

Table: Table 1: Hyperparameter search spaces and selected values

# 4. Evaluation Criteria

Because of the imbalance, models were compared on churn-class **precision** (share of flagged customers who really churn), **recall** (share of churners caught), and their harmonic mean **F1**, which is the primary metric. In a retention campaign a missed churner loses the customer, while a false alarm only costs an offer, so recall is weighted heavily, but precision cannot collapse. **ROC-AUC** and average precision (area under the precision–recall curve) measure ranking quality independent of the 0.5 threshold. Confusion matrices and train-versus-test F1 were used to check for overfitting, and 5-fold cross-validation F1 (mean ± standard deviation) to judge whether differences between models are reliable.

# 5. Experimental Results and Model Evaluation

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Baseline | 0.760 | 0.550 | 0.529 | 0.540 | 0.782 |
| KNN | Tuned | 0.709 | 0.472 | **0.802** | 0.594 | 0.817 |
| Logistic Regression | Baseline | **0.805** | **0.656** | 0.556 | 0.602 | 0.842 |
| Logistic Regression | Tuned | 0.743 | 0.510 | 0.786 | 0.619 | 0.840 |
| Random Forest | Baseline | 0.795 | 0.644 | 0.508 | 0.568 | 0.823 |
| Random Forest | Tuned | 0.763 | 0.537 | 0.783 | **0.637** | **0.845** |

Table: Table 2: Hold-out test results (1,409 customers, 374 churners)

| Model (tuned) | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | Test average precision |
|---|---|---|---|
| KNN | 0.616 ± 0.008 | 0.828 ± 0.009 | 0.585 |
| Logistic Regression | 0.630 ± 0.021 | 0.845 ± 0.012 | 0.632 |
| Random Forest | **0.640 ± 0.012** | **0.849 ± 0.010** | **0.656** |

Table: Table 3: Stratified 5-fold cross-validation on the training set and test average precision

| Model | Baseline train F1 | Baseline test F1 | Tuned train F1 | Tuned test F1 |
|---|---|---|---|---|
| KNN | 0.676 | 0.540 | 0.644 | 0.594 |
| Logistic Regression | 0.600 | 0.602 | 0.634 | 0.619 |
| Random Forest | 0.996 | 0.568 | 0.685 | 0.637 |

Table: Table 4: Train vs test F1 (overfitting check)

![Figure 4: Confusion matrices of the tuned models (test set)](../results/figures/comparison_confusion_matrices.png){width=100%}

![Figure 5: ROC curves of the tuned models](../results/figures/comparison_roc.png){width=55%}

![Figure 6: Precision–recall curves of the tuned models](../results/figures/comparison_pr_curve.png){width=55%}

**Discussion.** Tuning improved F1 for every algorithm (Table 2: KNN +0.05, LR +0.02, RF +0.07). The main gain came from handling imbalance: SMOTENC and class weights raised recall from about 0.51–0.56 to 0.78–0.80, while accuracy and precision fell. This is the expected trade-off when moving the decision boundary towards the minority class.

The baseline Random Forest overfitted severely (Table 4: train F1 0.996 vs test 0.568) because fully grown trees memorise the training data. Limiting depth to 10 and leaves to 10 samples reduced the gap to 0.05. Baseline KNN with k = 5 also overfitted; k = 29 smoothed the boundary. Logistic Regression showed almost no overfitting in either setting.

The **tuned Random Forest is marginally the best model**. Among the tuned models it has the highest F1 (0.637), precision, ROC-AUC (0.845) and average precision (0.656, Figure 6), catching 293 of 374 test churners (Figure 4). However, its cross-validated F1 (0.640 ± 0.012) is within one standard deviation of Logistic Regression (0.630 ± 0.021, Table 3), so the two are close to equivalent; Logistic Regression is fully interpretable and a reasonable alternative where explanations matter most. KNN is weakest and slowest at prediction. All models agree on the main drivers (month-to-month contract, short tenure, high monthly charges, fibre optic, electronic check; Table 5 and Figure 7), and these match the EDA.

| Feature | Coefficient | Odds ratio |
|---|---|---|
| Contract: month-to-month | 0.570 | 1.77 |
| MonthlyCharges | 0.463 | 1.59 |
| InternetService: fibre optic | 0.342 | 1.41 |
| PaperlessBilling: yes | 0.311 | 1.37 |
| PaymentMethod: electronic check | 0.232 | 1.26 |
| gender: male | 0.020 | 1.02 |
| Contract: two year | −0.675 | 0.51 |
| tenure | −0.863 | 0.42 |

Table: Table 5: Selected tuned Logistic Regression coefficients (standardised features; odds ratio = e^coefficient)

![Figure 7: Tuned Random Forest feature importance](../results/figures/rf_feature_importance.png){width=60%}

# 6. AI Ethics and Post-Deployment (Task 3)

## 6.1 Ethical strategies followed

* **Privacy and data protection.** Only an anonymised public teaching dataset was used and the identifier was removed immediately. A real deployment would need a lawful basis, privacy notice and purpose limitation under the Data Protection Act 2018 / UK GDPR.
* **Data minimisation and fairness.** Gender has no relationship with churn and is a protected characteristic; its influence was measured (LR odds ratio 1.02, Table 5; low RF importance, Figure 7) and it should be dropped in production. A subgroup check on the tuned RF showed similar recall and false-positive rates for men and women, but senior citizens had a false-positive rate of 0.44 against 0.22, reflecting their higher real churn. This disparity must be reviewed so seniors are not treated unfairly.
* **Transparency.** LR odds ratios (Table 5) and RF importances (Figure 7) are reported so decisions can be explained.
* **Honest evaluation.** A held-out test set, leakage-free pipelines, a single metric for all models and reporting of both baseline and tuned results avoid over-claiming performance.
* **Accountability and reproducibility.** Fixed random seeds, pinned libraries and full Git history follow the BCS Code of Conduct's (BCS, 2022) expectations of professional competence and integrity.
* **Human oversight.** The model only ranks customers for a retention team; it never changes a contract or price automatically, avoiding solely automated decisions with significant effects.

## 6.2 Post-deployment strategies

1. **Performance monitoring** – compare predictions with actual churn each month and alert if F1 drops noticeably below the test score.
2. **Drift detection** – monitor feature distributions (e.g. Population Stability Index) because price changes, new products or competitor offers change customer behaviour.
3. **Retraining and versioning** – retrain on recent data on a schedule or when drift is detected, and promote a new version only if it beats the current model on fresh data; keep data, code and model versions traceable.
4. **Fairness monitoring** – track recall and false-positive rate by gender and age group every cycle.
5. **Threshold and impact review** – adjust the decision threshold to the retention budget and measure real uplift with A/B tests, keeping a random control group to avoid feedback loops.
6. **Security and documentation** – restrict access to customer data, honour objections to profiling, and maintain a model card describing intended use and limitations.

# 7. Limitations and Future Enhancements

**Limitations.** The dataset is a small, static snapshot from one fictional provider with no timestamps, so it cannot capture seasonality or when churn happens. Precision is only about 0.5, meaning half of flagged customers would not have left. Multicollinearity between tenure, monthly and total charges limits LR coefficient interpretation. The engineered feature `NumProtectionServices` was designed after exploring the full dataset, including the test rows, which is a mild form of leakage. Hyperparameter grids were bounded by computing time, and test results come from a single train/test split.

**Future enhancements.** Optimise the decision threshold against the cost of retention offers; try gradient boosting (e.g. XGBoost) and stacking ensembles; use nested cross-validation for a less biased estimate; apply SHAP for per-customer explanations; add behavioural data such as support calls and usage; and model *time to churn* with survival analysis.

# 8. Conclusion

The EDA showed that contract type, tenure, internet service, payment method and protection add-ons drive churn. After careful cleaning, feature engineering and leakage-free preprocessing, three models were tuned with stratified cross-validation. Handling class imbalance was the most important factor, and the tuned Random Forest performed marginally best (F1 0.637, ROC-AUC 0.845), with Logistic Regression a close, more interpretable alternative.

# References

BCS (2022) *BCS Code of Conduct*. Swindon: BCS, The Chartered Institute for IT.

Breiman, L. (2001) 'Random Forests', *Machine Learning*, 45(1), pp. 5–32.

Chawla, N.V., Bowyer, K.W., Hall, L.O. and Kegelmeyer, W.P. (2002) 'SMOTE: Synthetic Minority Over-sampling Technique', *Journal of Artificial Intelligence Research*, 16, pp. 321–357.

Géron, A. (2022) *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. 3rd edn. Sebastopol: O'Reilly.

IBM (2018) *Telco Customer Churn* [dataset]. Available at: https://www.kaggle.com/datasets/blastchar/telco-customer-churn (Accessed: 10 December 2026).

Pedregosa, F. *et al.* (2011) 'Scikit-learn: Machine Learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.

# Acknowledgement of GenAI use

I acknowledge use of Claude (Anthropic) from https://claude.ai to help me complete my assessment in the following ways:

* To help me create a structured outline for my assessment.
* To help me improve the wording and/or phrasing in my assessment.
* To help in the following ways not covered by the above: generating and debugging the Python source code for data preprocessing, model training, hyperparameter tuning and evaluation, and drafting sections of this report, which I then reviewed, ran and verified.

I entered the following prompts on [INSERT DATE(S)]: [INSERT PROMPTS] and [INSERT DESCRIPTION OF HOW THE GENERATED CONTENT WAS USED].

# Appendix A – Source Code

The complete source code is reproduced below as text. It is also available in the public GitHub repository.
