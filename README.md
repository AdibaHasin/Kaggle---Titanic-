Titanic Survival Prediction (Kaggle)

Overview
This project tackles the classic [Kaggle Titanic competition (https://www.kaggle.com/competitions/titanic)].  
The challenge: predict whether a passenger survived given features like age, sex, and passenger class.  

It’s a beginner-friendly ML task but teaches many fundamentals:
- Data cleaning and preprocessing
- Feature engineering
- Logistic regression modeling
- Cross-validation for reliable evaluation

Steps in the Project
1. Data Cleaning
   - Filled missing `Age` with median values per sex
   - Filled missing `Embarked` with mode
   - Filled missing `Fare` with median

2. Feature Engineering
   - `Sex_encoded` (male = 0, female = 1)
   - `FamilySize` = SibSp + Parch + 1
   - `IsAlone` = 1 if FamilySize == 1, else 0
   - `FarePerPerson` = Fare / FamilySize
   - (Explored correlation matrices before and after feature engineering)

3. Model
   - Logistic Regression (`sklearn.linear_model.LogisticRegression`)
   - Evaluation with Stratified 5-Fold Cross Validation and single train/validation split

4. Evaluation
   - Accuracy from single train-test split: ~0.78–0.80  
   - Average CV accuracy (5 folds): ~0.78–0.79 (stable estimate)  

Results
- Logistic Regression baseline: ~78–79% CV accuracy
- Kaggle submission score: 0.76

How to Run
1. Clone this repo
2. Install requirements:  
   bash
   pip install -r requirements.txt
