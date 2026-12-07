import numpy as np
import pandas as pd
import pickle
bi_df = pd.read_csv('G3.csv')
bi_df = bi_df.drop(columns=['enterprise_group_id', 'display_name', 'enterprise_group_name', 'group_root_lei', 'website', 'website_source', 'employees_source', 'revenue_source', 'net_income_source', 'market_cap_source'])
bi_df = bi_df.drop(columns=["market_cap", "market_cap_date", "market_cap_currency"])
bi_df = bi_df.dropna().reset_index(drop=True)
bi_df=bi_df.drop(['enterprise_group_entity_status','enterprise_group_jurisdiction','net_income_currency'], axis =1)

# converting  is_standalone_entity to integer
bi_df["is_standalone_entity"] = bi_df["is_standalone_entity"].astype("int8")
bi_df = bi_df.drop(
    bi_df.index[bi_df["company_type"].astype("string").str.strip().str.casefold() == "avolon.aero"]
).copy()
bi_df = pd.get_dummies(bi_df,dtype="int8")
x = bi_df.drop(['revenue'],axis=1)
y = bi_df['revenue']
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test =train_test_split(
    x,y,test_size=0.2,random_state=42
)

# PRESERVING COLUMNS FOR LATER
feature_columns = x.columns.tolist()
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Initialize and train the Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model = model.fit(x_train, y_train)

# Make predictions and evaluate
y_pred = model.predict(x_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

pickle.dump(model,open('model.pkl','wb'))            # convert the model to bits and store it as pickle
pickle.dump(feature_columns,open('feature_columns.pkl','wb'))