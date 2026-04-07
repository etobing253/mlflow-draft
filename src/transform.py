import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def clean_price(data: pd.DataFrame) -> float:
    data["price"] = data["price"].str.replace("$", "")
    data["price"] = data["price"].str.replace(",", "")
    data["price"] = data["price"].astype(float)
    
    return data


def mapping_value(value: str) -> int:
    if value == "No":
        return 0
    
    else:
        return value
    
    
def mapping_boolean(value: bool) -> int:
    if value is True:
        return 1
    
    else:
        return 0
    
    
def split_data(data: pd.DataFrame) -> None:
    # set target
    target_col = "price"
    
    # set target col
    y = data[target_col]
    
    X = data.drop(columns = target_col, axis = 1)
    
    # validation
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                        test_size = 0.2,
                                                        random_state = 42)
    
    # Validasi
    print('X_train shape :', X_train.shape)
    print('y_train shape :', y_train.shape)
    print('X_test shape  :', X_test.shape)
    print('y_test shape  :', y_test.shape)
    
    return X_train, X_test, y_train, y_test


def split_num_cat(data: pd.DataFrame) -> pd.DataFrame:
    CATEGORICAL_COLS = ["city", "bedrooms", "bathrooms", "floors",
                        "waterfront", "view", "condition"]

    NUMERICAL_COLS = ["sqft_living", "sqft_lot", "sqft_above",
                      "sqft_basement", "yr_built", "yr_renovated"]
    
    data_cat = data[CATEGORICAL_COLS].copy()
    data_num = data[NUMERICAL_COLS].copy()
    
    return data_cat, data_num


def casting_data(data: pd.Series) -> pd.DataFrame:
    CASTING_COLS = ["sqft_basement", "yr_renovated"]

    for col in CASTING_COLS:
        data[col] = data[col].astype(int)
        
    return data


def mapping_city(data: pd.DataFrame) -> pd.DataFrame:
    CITY_MAPPING = {
        'Woodinville': 1,
        'Kirkland': 2,
        'Sammamish': 3,
        'Seattle': 4,
        'Bellevue': 5,
        'Bothell': 6,
        'Renton': 7,
        'Issaquah': 8,
        'Redmond': 9,
        'SeaTac': 10,
        'Federal Way': 11,
        'Kent': 12,
        'Mercer Island': 13,
        'Burien': 14,
        'Lake Forest Park': 15,
        'Maple Valley': 16,
        'North Bend': 17,
        'Auburn': 18,
        'Covington': 19,
        'Kenmore': 20,
        'Newcastle': 21,
        'Des Moines': 22,
        'Enumclaw': 23,
        'Duvall': 24,
        'Yarrow Point': 25,
        'Shoreline': 26,
        'Tukwila': 27,
        'Preston': 28,
        'Carnation': 29,
        'Black Diamond': 30,
        'Beaux Arts Village': 31,
        'Snoqualmie': 32,
        'Medina': 33,
        'Ravensdale': 34,
        'Algona': 35,
        'Snoqualmie Pass': 36,
        'Fall City': 37,
        'Vashon': 38,
        'Normandy Park': 39,
        'Skykomish': 40,
        'Milton': 41,
        'Pacific': 42,
        'Clyde Hill': 43,
        'Inglewood-Finn Hill': 44
    }

    data["city"] = data["city"].replace(CITY_MAPPING)

    return data


def ohe_fit(data_train: pd.DataFrame):
    ohe = OneHotEncoder(sparse_output = False, handle_unknown = "ignore")
    
    ohe.fit(data_train[["waterfront"]])
    
    return ohe


def ohe_transform(data: pd.DataFrame, ohe) -> pd.DataFrame:
    ohe_feat = ohe.transform(data[["waterfront"]])
    
    # create dataframe
    feature_names = ohe.get_feature_names_out(["waterfront"])
    ohe_df = pd.DataFrame(ohe_feat, columns = feature_names, index = data.index)
    
    final_df = pd.concat([data, ohe_df], axis = 1)

    final_df = final_df.drop(columns = ["waterfront"])
    
    return final_df


def concat_data(data_cat: pd.DataFrame, data_num: pd.DataFrame) -> pd.DataFrame:
    final_data = pd.concat([data_cat, data_num], axis = 1)
    
    return final_data
