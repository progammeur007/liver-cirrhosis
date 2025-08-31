:

🩺 Liver Cirrhosis Stage Detection
📌 Objective

Build a machine learning system that predicts the stage of liver cirrhosis (1, 2, or 3) based on patient clinical and biochemical data.

📊 Dataset

The dataset comes from a Mayo Clinic study on primary biliary cirrhosis (PBC) (1974–1984).
It includes features such as:

Demographics: Age, Sex

Clinical signs: Ascites, Hepatomegaly, Edema, Spiders

Biochemical markers: Bilirubin, Cholesterol, Albumin, Copper, SGOT, Platelets, Prothrombin, etc.

Target: Stage (1, 2, or 3)

⚙️ Approach

Data Preprocessing:

Handled categorical → numerical encoding

Normalized continuous variables

Train-test split

Models Tested:

Logistic Regression

Random Forest (best performance ✅)

Evaluation Metrics:

Accuracy

Macro-F1 Score

Confusion Matrix

ROC Curves

🏆 Results

Random Forest: ~95% accuracy on test set

Logistic Regression: ~58% accuracy
