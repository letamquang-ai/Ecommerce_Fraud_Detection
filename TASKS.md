# Real-Time Payment Fraud Detection

End-to-end fraud detection for an e-commerce platform (data → model → deployed API → monitoring).
Each member owns **one task**. Tasks are listed in the order the work flows through the project.

| Task | Name | Modules | Depends on | Member | Done |
|---|------|---------|------------|--------|------|
| 1 | Data Generation & Cleaning | 1, 3 | None | Hoang Van Nhan 20235542 | Yes |
| 2 | EDA & Fraud Pattern Analysis | 2 (+ lead for 8) | T1 (raw merged data) | Le Tam Quang 20230089 | Yes |
| 3 | Feature Engineering & Model Development | 4, 5 | T1, T2 | Le Van Tuan Anh 202416657 | Yes |
| 4 | Imbalance Handling, Evaluation & Threshold | 4–5 (imbalance, metrics, threshold) | T3 (trained models) | Nguyen Gia Khanh 20235513 | [Yes](reports/evaluation/decision_memo.md) |
| 5 | Deployment & Monitoring | 6, 7 | T3, T4 (final model) | Nguyen Phu An 20235466 | No |

**Module 8 (Final Report and Presentation)** is shared. Every member writes the section on their own task. T2 compiles the report and slides.

---

## Task 1: Data Generation & Cleaning

### What it is
Build the dataset the whole team will use. Combine the Kaggle *Online Payments Fraud Detection* dataset with synthetic contextual data you generate in Python, document it, then clean it. Everything downstream depends on this data being realistic and trustworthy.

### Requirements
**Business framing (Module 1)**
- Write a short business problem statement and define the KPIs: fraud rate, false-positive rate, financial loss avoided.

**Synthetic data (Module 1)**
- Generate extra fields with Python (Faker plus custom business logic), for example: customer account age, device/browser fingerprint, shipping vs. billing address mismatch, number of failed payment attempts, IP-to-billing-country distance, time-of-day pattern.
- Make the fields realistic and plausibly linked to the fraud label (e.g., fraud has a higher chance of address mismatch or repeated failed attempts), without making the label trivially predictable.
- Justify the realism of every generated field.

**Data dictionary (Module 1)**
- For every synthetic field, record: column name, data type, unit, valid range, generation logic or business assumption.
- Deliver as Excel or Markdown.

**Cleaning (Module 3, done after EDA findings arrive from T2)**
- Handle missing values, duplicates, and inconsistent categories.
- Treat outliers (implausible amounts, invalid timestamps).
- Document every decision with before/after comparisons.

### Deliverables
- Data generation script and the merged raw dataset
- Data dictionary (`.xlsx` or `.md`)
- Cleaning notebook/script and the cleaned dataset
- Cleaning log (before/after comparisons)

### Hands off to
T2 receives the merged raw data first. T3 and T4 receive the cleaned dataset.

---

## Task 2: EDA & Fraud Pattern Analysis

### What it is
Explore the merged dataset to understand what fraud looks like, and communicate that through clear visuals. Your findings guide both cleaning (Task 1) and feature ideas (Task 3). You also compile the final report.

### Requirements
**EDA (Module 2)**
- Analyze distributions, outliers, and correlations.
- Quantify the class imbalance (exact fraud percentage).
- Compare fraud rates across transaction types, channels, and time windows.
- Create visualizations of fraud patterns, such as transaction amount vs. fraud likelihood and geographic mismatch patterns.
- Write up key insights in plain language (what the chart shows and why it matters for the business).

**Feedback loop**
- Send T1 a list of data quality issues you find (missing values, outliers, odd categories).
- Send T3 a list of candidate risk signals worth turning into features.

**Final report (Module 8)**
- Compile the team's final report (PDF) and slides (PPTX), and coordinate the presentation.
- Draft the risk-policy recommendations (which signals trigger manual review vs. auto-block), using inputs from T3 and T4.

### Deliverables
- EDA notebook with visualizations
- Short insights summary
- Final report (PDF) and slides (PPTX)

### Hands off to
T1 (data issues), T3 (feature ideas), and the whole team (report compilation).

---

## Task 3: Feature Engineering & Model Development

### What it is
Turn the cleaned data into model-ready features and train the candidate classifiers. This is the core of the predictive work.

### Requirements
**Feature engineering (Module 4)**
- Build risk-signal features: transaction velocity per account, address mismatch flag, new-device flag, time-since-last-purchase.
- Encode categorical variables and scale numerical features.
- Perform feature selection and explain the choices.
- Build the feature pipeline as reusable code (for example, a scikit-learn `Pipeline`), so a **single incoming transaction** can be transformed the same way at the API. Do not rely on notebook-only steps.

**Model development (Module 5)**
- Train and compare: Logistic Regression, Random Forest, and XGBoost or LightGBM.
- Use a time-aware or stratified train/test split, and avoid data leakage.
- Tune hyperparameters and report the comparison.
- Coordinate with T4 on how class imbalance is handled during training.

### Deliverables
- Feature engineering code and the saved pipeline
- Model training notebook/script
- Saved trained models (lightweight enough for free-tier hosting)
- Model comparison summary

### Hands off to
T4 (models and predictions for evaluation) and T5 (final pipeline and model file).

---

## Task 4: Imbalance Handling, Evaluation & Threshold Selection

### What it is
Make sure the models are judged on the right terms for fraud data. Accuracy is misleading when fraud is rare, so you own the imbalance strategy, the metrics, and the final decision threshold that reflects the business trade-off.

### Requirements
**Imbalance handling (Module 4)**
- Compare approaches such as SMOTE, undersampling, and class weights.
- Apply resampling only to training data, never to the test set.

**Evaluation (Module 5)**
- Evaluate every model with imbalance-appropriate metrics: AUC-PR, precision, recall, F1.
- Build a **cost-based metric**: cost of a missed fraud vs. cost of a false alarm. State your cost assumptions clearly (for example, average fraud loss vs. cost of manually reviewing or declining a good order).

**Threshold selection (Module 5)**
- Choose the operating threshold that minimizes expected cost or otherwise reflects the fraud-loss vs. customer-friction trade-off.
- Propose score bands (for example: auto-approve, manual review, auto-block) to support the risk-policy recommendations.

**Final recommendation**
- Recommend the final model with justification, and give T5 the threshold and bands.

### Deliverables
- Imbalance comparison results
- Evaluation notebook (metrics tables, PR curves, cost curve)
- Chosen threshold, score bands, and written justification

### Hands off to
T5 (final threshold and bands) and T2 (inputs for risk-policy recommendations).

---

## Task 5: Deployment & Monitoring

### What it is
Put the final model into a live application and set up monitoring that shows whether it is still working over time. A working public link is required for grading.

### Requirements
**Deployment (Module 6)**
- Package the model as an API (FastAPI or Flask) that scores one transaction in real time and returns a risk score and decision band.
- Build a Streamlit demo that simulates a fraud analyst review queue (transactions, scores, approve / review / block status).
- Deploy to a cloud free tier (Render, Hugging Face Spaces, Streamlit Community Cloud, or equivalent).
- Pin versions in `requirements.txt`, keep secrets out of the repo, and handle free-tier cold starts.
- Test the live link from another device or network before each checkpoint.

**Monitoring (Module 7)**
- Track data drift by comparing incoming transactions to the training data (for example, with the Evidently library).
- Track precision and recall on a rolling window.
- Build a simple monitoring dashboard or report.
- Define **retraining triggers**, such as a drift threshold or a drop in recall below a set level.

**Repository**
- Keep the GitHub repo organized with a clear README and run instructions.

### Deliverables
- Deployed API and review-queue demo (live links)
- Monitoring dashboard or Evidently report (notebook or HTML)
- Documented retraining triggers
- Clean GitHub repository

### Depends on
Final pipeline and model (T3), threshold and bands (T4).
