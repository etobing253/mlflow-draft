from src.transform import (split_num_cat, casting_data, mapping_city,
                           ohe_transform, concat_data, mapping_value,
                           mapping_boolean)
import joblib
import pandas as pd


# combine all the process into one function
def cleaning_data_process(data: pd.DataFrame):
    ohe_object = joblib.load("ohe_object.pkl")
    
    data["waterfront"] = data["waterfront"].apply(mapping_boolean)
    
    data["sqft_basement"] = data["sqft_basement"].apply(mapping_value)
    data["yr_renovated"] = data["yr_renovated"].apply(mapping_value)
    
    data_cat, data_num = split_num_cat(data = data)
    
    data_num = casting_data(data = data_num)
    
    data_cat = mapping_city(data = data_cat)
    
    data_cat = ohe_transform(data = data_cat, ohe = ohe_object)
    
    final_data = concat_data(data_cat, data_num)
    
    return final_data
