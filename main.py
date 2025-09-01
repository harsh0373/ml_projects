import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.ensemble import  RandomForestRegressor



MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(numattr,catattr):

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline
    cat_pipeline = Pipeline([
        # ("ordinal", OrdinalEncoder())  # Use this if you prefer ordinal encoding
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, numattr),
        ("cat", cat_pipeline, catattr),
    ])

    return full_pipeline


if  not os.path.exists(MODEL_FILE):
    #lets train the model
    housing = pd.read_csv("housing.csv")

    # 2. Create a stratified test set based on income category
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for trainidx, testidx in split.split(housing, housing["income_cat"]):
        train = housing.loc[trainidx].drop("income_cat", axis=1)
        housing.loc[testidx].drop("income_cat", axis=1).to_csv("input.csv",index=False)

    housing = train.copy()

        # 3. Separate predictors and labels
    housing_label = housing["median_house_value"].copy()
    housing_pdrs = housing.drop("median_house_value", axis=1)

        # 4. Separate numerical and categorical columns
    numattr = housing_pdrs.drop("ocean_proximity", axis=1).columns.tolist()
    catattr = ["ocean_proximity"]



    pipeline= build_pipeline(numattr,catattr)
    processed_housing=pipeline.fit_transform(housing_pdrs)


    model= RandomForestRegressor(random_state=42)
    model.fit(processed_housing,housing_label)
    joblib.dump(model, MODEL_FILE )
    joblib.dump(pipeline, PIPELINE_FILE )
    print("model is trained Congrats")


else :
    #lets do inference 
    model=joblib.load(MODEL_FILE)
    pipeline=joblib.load(PIPELINE_FILE)

    input_data=pd.read_csv('input.csv')
    trans_input=pipeline.transform(input_data)
    predictions= model.predict(trans_input)
    input_data['median_house_value']=predictions
    input_data.to_csv("output.csv",index=False)
    print("Predictio is ready result in output.csv!")
