# Credit-Card-Fraud-Detection-using-Machine-Learning
1. Project Overview
This project tackles the critical problem of financial fraud by building a machine learning model to automatically identify fraudulent credit card transactions. The model is trained on a highly imbalanced real-world dataset and achieves exceptionally high accuracy. The key challenge addressed is the massive disparity between normal and fraudulent transactions.
2. Tools & Technologies Used
•	Programming Language: Python
•	Libraries:
o	pandas, numpy: For data manipulation and analysis.
o	scikit-learn (sklearn): For machine learning (data preprocessing, model training, evaluation).
o	matplotlib, seaborn: For data visualization.
•	Algorithm: Random Forest Classifier.
3. The Dataset (creditcard.csv)
•	The dataset contains credit card transactions made over two days.
•	It comprises 284,807 transactions in total.
•	Features:
o	Time: Seconds elapsed between transaction and first transaction.
o	V1 - V28: Principal components obtained from a PCA transformation. These are the main features used for prediction. The original features are hidden for confidentiality.
o	Amount: The monetary value of the transaction.
o	Class: The target variable. 0 = Legitimate transaction, 1 = Fraudulent transaction.
•	Key Characteristic: Extreme Class Imbalance. The dataset is highly skewed, which is typical for fraud detection.
o	Legitimate transactions (Class 0): 284,315 (99.83%)
o	Fraudulent transactions (Class 1): 492 (0.17%)
4. Project Steps & Methodology
Step 1: Data Loading and Inspection
•	The data is loaded into a Pandas DataFrame using pd.read_csv().
•	.head() is used to inspect the first few rows, confirming the structure of the data (V1-V28 features, Amount, and Class).
Step 2: Data Preprocessing & Exploration
•	Null Check: .isnull().sum() confirms there are no missing values in the dataset, which is crucial for model training.
•	Class Distribution Analysis: The code calculates and prints the number of legitimate vs. fraudulent cases, quantifying the severe class imbalance.
Step 3: Data Visualization
•	A pie chart is created to visually emphasize the class imbalance. The fraudulent slice is exploded to make the tiny 0.17% segment visible.
Step 4: Data Preparation for Modeling
•	Feature-Target Separation: The features (X) are created by dropping the 'Class' and 'Time' columns. The 'Time' column is likely removed as it may not be a reliable feature for a general model. The target (y) is the 'Class' column.
•	Feature Scaling: The features (V1-V28 and Amount) are standardized using StandardScaler. This transforms the data to have a mean of 0 and a standard deviation of 1, which is important for many machine learning algorithms, especially those based on distances.
Step 5: Train-Test Split
•	The data is split into training and testing sets (X_train, X_test, y_train, y_test).
•	test_size=0.1: 10% of the data is held back for testing.
•	stratify=y: This is a critical step for imbalanced data. It ensures that the ratio of fraudulent to legitimate transactions is the same in both the training and test sets.
Step 6: Model Selection and Training
•	Algorithm Choice: Random Forest Classifier. This is a powerful ensemble method well-suited for this task due to its high accuracy and ability to handle complex relationships.
•	Handling Imbalance: The key parameter class_weight='balanced' is used. This tells the model to penalize mistakes on the minority class (fraud) more heavily than mistakes on the majority class. This is essential to prevent the model from simply always predicting "not fraud."
•	The model is then trained (.fit()) on the scaled training data.
Step 7: Model EvaluationThe trained model is used to make predictions (y_pred) on the unseen test data. Its performance is evaluated using two main tools:
1.	Confusion Matrix: Provides a breakdown of correct and incorrect predictions.
2.	Classification Report: Provides key performance metrics (Precision, Recall, F1-Score).
5. Results and Interpretation
The model performed exceptionally well. Here’s what the results mean:
Confusion Matrix:
	Predicted Legit	Predicted Fraud
Actual Legit	28,430 (TN)	2 (FP)
Actual Fraud	12 (FN)	37 (TP)
•	True Negatives (TN): 28,430 - Correctly identified legitimate transactions.
•	False Positives (FP): 2 - Only 2 legitimate transactions were incorrectly flagged as fraud. This is a very low "false alarm" rate, which is good for customer experience.
•	False Negatives (FN): 12 - 12 fraudulent transactions were missed by the model. In fraud detection, minimizing this number is the highest priority.
•	True Positives (TP): 37 - Correctly identified fraudulent transactions.
Classification Report (Focus on Fraud Class - 1):
•	Precision (0.9487): When the model predicts fraud, it is correct ~95% of the time. This is high, meaning the fraud investigation team can trust its alerts.
•	Recall (Sensitivity) (0.7551): The model successfully detects ~75.5% of all actual fraud cases in the test set. This is good but indicates room for improvement; about 1 in 4 fraud cases slips through.
•	F1-Score (0.8409): A harmonic mean of Precision and Recall. A score of 0.84 is very good for the minority class in such an imbalanced dataset.
•	Accuracy (0.9995): The overall accuracy is 99.95%, but this metric is misleading for imbalanced data. A model that always predicted "not fraud" would have 99.83% accuracy. The other metrics are far more important.
6. Feature Importance Analysis
The project identifies the most important factors for predicting fraud by plotting the feature importances from the Random Forest model.
•	The top 3 most important features are V10, V4, and V14. These PCA components are the strongest drivers in distinguishing fraudulent transactions from legitimate ones.
•	This analysis is crucial for interpretability. It tells analysts and investigators which underlying transaction characteristics (e.g., time, location, amount patterns hidden in the PCA components) are most associated with fraud.
7. Conclusion and Business Impact
This project successfully built a highly accurate machine learning model for fraud detection.
•	Strength: The model achieves high precision (95%) and good recall (75.5%) on an extremely challenging, imbalanced dataset while generating very few false positives (only 2).
•	Business Impact: Deploying such a model could save a financial institution millions of dollars by automatically blocking fraudulent transactions in real-time. The low false positive rate ensures a smooth customer experience.

