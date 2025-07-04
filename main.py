# # Model Backend - FastAPI Service
#
# from fastapi import FastAPI, HTTPException, Depends
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from typing import List, Dict, Optional, Any
# import pandas as pd
# import numpy as np
# import pickle
# import os
# from datetime import datetime
# import logging
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.svm import SVC
# from sklearn.linear_model import LogisticRegression
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score
# import joblib
#
# # Configure logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)
#
# app = FastAPI(title="Titanic Model Backend", version="1.0.0")
#
# # Enable CORS
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
#
#
# # Data models
# class PassengerData(BaseModel):
#     pclass: int  # 1, 2, or 3
#     sex: str  # "male" or "female"
#     age: int  # 0-100
#     fare: float  # 0-500
#     traveled_alone: bool
#     embarked: str  # "C", "Q", or "S"
#     title: str  # "Master", "Miss", "Mr", "Mrs", "Rare"
#
#
# class PredictionRequest(BaseModel):
#     passenger: PassengerData
#     model_names: List[str]
#
#
# class PredictionResponse(BaseModel):
#     predictions: Dict[str, Dict[str, Any]]  # model_name -> {prediction, probability}
#
#
# class TrainModelRequest(BaseModel):
#     model_name: str
#     algorithm: str  # "random_forest", "decision_tree", "knn", "svm", "logistic_regression"
#     features: List[str]
#
#
# class ModelInfo(BaseModel):
#     id: str
#     name: str
#     algorithm: str
#     features: List[str]
#     accuracy: float
#     created_at: str
#     is_default: bool
#
#
# # Global variables
# models = {}
# model_metadata = {}
# dataset = None
# feature_encoders = {}
#
# # Default algorithms mapping
# ALGORITHMS = {
#     "random_forest": RandomForestClassifier,
#     "decision_tree": DecisionTreeClassifier,
#     "knn": KNeighborsClassifier,
#     "svm": SVC,
#     "logistic_regression": LogisticRegression
# }
#
#
# def load_dataset():
#     """Load and preprocess the Titanic dataset"""
#     global dataset, feature_encoders
#
#     try:
#         # Load the dataset
#         df = pd.read_csv("titanic.csv")
#
#         # Rename columns to match our schema
#         df.columns = ['Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
#
#         # Add Embarked column (simulate missing data with random values)
#         np.random.seed(42)
#         embarked_values = np.random.choice(['C', 'Q', 'S'], size=len(df), p=[0.2, 0.1, 0.7])
#         df['Embarked'] = embarked_values
#
#         # Extract title from name
#         df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
#         title_mapping = {
#             'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master'
#         }
#         df['Title'] = df['Title'].map(title_mapping).fillna('Rare')
#
#         # Create IsAlone feature
#         df['IsAlone'] = ((df['SibSp'] + df['Parch']) == 0).astype(int)
#
#         # Create Age*Class interaction
#         df['Age_Class'] = df['Age'] * df['Pclass']
#
#         # Fill missing ages with median
#         df['Age'].fillna(df['Age'].median(), inplace=True)
#
#         # Encode categorical variables
#         le_sex = LabelEncoder()
#         le_embarked = LabelEncoder()
#         le_title = LabelEncoder()
#
#         df['Sex_encoded'] = le_sex.fit_transform(df['Sex'])
#         df['Embarked_encoded'] = le_embarked.fit_transform(df['Embarked'])
#         df['Title_encoded'] = le_title.fit_transform(df['Title'])
#
#         # Store encoders
#         feature_encoders = {
#             'sex': le_sex,
#             'embarked': le_embarked,
#             'title': le_title
#         }
#
#         dataset = df
#         logger.info(f"Dataset loaded successfully with {len(df)} records")
#         return df
#
#     except Exception as e:
#         logger.error(f"Error loading dataset: {e}")
#         raise
#
#
# def preprocess_passenger_data(passenger: PassengerData) -> np.ndarray:
#     """Convert passenger data to model input format"""
#     try:
#         # Convert boolean to int
#         is_alone = 1 if passenger.traveled_alone else 0
#
#         # Encode categorical variables
#         sex_encoded = feature_encoders['sex'].transform([passenger.sex])[0]
#         embarked_encoded = feature_encoders['embarked'].transform([passenger.embarked])[0]
#         title_encoded = feature_encoders['title'].transform([passenger.title])[0]
#
#         # Create Age*Class interaction
#         age_class = passenger.age * passenger.pclass
#
#         # Return feature vector in the order expected by models
#         features = [
#             passenger.pclass,  # Pclass
#             sex_encoded,  # Sex
#             passenger.age,  # Age
#             passenger.fare,  # Fare
#             embarked_encoded,  # Embarked
#             title_encoded,  # Title
#             is_alone,  # IsAlone
#             age_class  # Age*Class
#         ]
#
#         return np.array(features).reshape(1, -1)
#
#     except Exception as e:
#         logger.error(f"Error preprocessing passenger data: {e}")
#         raise
#
#
# def train_default_models():
#     """Train all default models on startup"""
#     global models, model_metadata
#
#     if dataset is None:
#         load_dataset()
#
#     # Define feature columns
#     feature_columns = ['Pclass', 'Sex_encoded', 'Age', 'Fare', 'Embarked_encoded', 'Title_encoded', 'IsAlone',
#                        'Age_Class']
#
#     X = dataset[feature_columns]
#     y = dataset['Survived']
#
#     # Split data
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
#     # Train each algorithm
#     for algo_name, algo_class in ALGORITHMS.items():
#         try:
#             logger.info(f"Training {algo_name} model...")
#
#             # Configure algorithm parameters
#             if algo_name == "random_forest":
#                 model = algo_class(n_estimators=100, random_state=42)
#             elif algo_name == "svm":
#                 model = algo_class(probability=True, random_state=42)
#             elif algo_name == "knn":
#                 model = algo_class(n_neighbors=5)
#             else:
#                 model = algo_class(random_state=42)
#
#             # Train model
#             model.fit(X_train, y_train)
#
#             # Calculate accuracy
#             y_pred = model.predict(X_test)
#             accuracy = accuracy_score(y_test, y_pred)
#
#             # Store model
#             model_id = f"default_{algo_name}"
#             models[model_id] = model
#             model_metadata[model_id] = {
#                 "id": model_id,
#                 "name": algo_name.replace("_", " ").title(),
#                 "algorithm": algo_name,
#                 "features": feature_columns,
#                 "accuracy": round(accuracy, 4),
#                 "created_at": datetime.now().isoformat(),
#                 "is_default": True
#             }
#
#             # Save model to disk
#             model_path = f"models/{model_id}.pkl"
#             os.makedirs("models", exist_ok=True)
#             joblib.dump(model, model_path)
#
#             logger.info(f"Trained {algo_name} with accuracy: {accuracy:.4f}")
#
#         except Exception as e:
#             logger.error(f"Error training {algo_name}: {e}")
#
#
# @app.on_event("startup")
# async def startup_event():
#     """Initialize models on startup"""
#     logger.info("Starting Model Backend...")
#
#     # Load existing models or train new ones
#     if os.path.exists("models") and os.listdir("models"):
#         logger.info("Loading existing models from disk...")
#         for model_file in os.listdir("models"):
#             if model_file.endswith(".pkl"):
#                 model_id = model_file.replace(".pkl", "")
#                 try:
#                     model = joblib.load(f"models/{model_file}")
#                     models[model_id] = model
#                     logger.info(f"Loaded model: {model_id}")
#                 except Exception as e:
#                     logger.error(f"Error loading model {model_id}: {e}")
#     else:
#         logger.info("No existing models found. Training default models...")
#         train_default_models()
#
#
# @app.get("/")
# async def root():
#     return {"message": "Titanic Model Backend API", "version": "1.0.0"}
#
#
# @app.get("/health")
# async def health_check():
#     return {"status": "healthy", "models_loaded": len(models)}
#
#
# @app.post("/api/predict", response_model=PredictionResponse)
# async def predict_survival(request: PredictionRequest):
#     """Make survival predictions using specified models"""
#     try:
#         # Preprocess passenger data
#         features = preprocess_passenger_data(request.passenger)
#
#         predictions = {}
#
#         for model_name in request.model_names:
#             # Find model by name or ID
#             model_id = None
#             for mid, metadata in model_metadata.items():
#                 if metadata["name"].lower() == model_name.lower() or mid == model_name:
#                     model_id = mid
#                     break
#
#             if model_id is None or model_id not in models:
#                 raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
#
#             model = models[model_id]
#
#             # Make prediction
#             prediction = model.predict(features)[0]
#
#             # Get probability if available
#             probability = None
#             if hasattr(model, "predict_proba"):
#                 proba = model.predict_proba(features)[0]
#                 probability = {
#                     "survived": float(proba[1]),
#                     "died": float(proba[0])
#                 }
#
#             predictions[model_name] = {
#                 "prediction": "Survived" if prediction == 1 else "Did not survive",
#                 "prediction_value": int(prediction),
#                 "probability": probability
#             }
#
#         return PredictionResponse(predictions=predictions)
#
#     except Exception as e:
#         logger.error(f"Error making prediction: {e}")
#         raise HTTPException(status_code=500, detail=str(e))
#
#
# @app.get("/api/models", response_model=List[ModelInfo])
# async def get_models():
#     """Get list of all available models"""
#     return list(model_metadata.values())
#
#
# @app.get("/api/features")
# async def get_features():
#     """Get list of available features for training"""
#     if dataset is None:
#         load_dataset()
#
#     features = [
#         {"name": "Pclass", "description": "Passenger class (1st, 2nd, 3rd)"},
#         {"name": "Sex", "description": "Gender (Male, Female)"},
#         {"name": "Age", "description": "Age in years"},
#         {"name": "Fare", "description": "Ticket fare"},
#         {"name": "Embarked", "description": "Port of embarkation"},
#         {"name": "Title", "description": "Title extracted from name"},
#         {"name": "IsAlone", "description": "Whether passenger traveled alone"},
#         {"name": "Age_Class", "description": "Age * Class interaction"}
#     ]
#
#     return {"features": features}
#
#
# @app.post("/api/train")
# async def train_model(request: TrainModelRequest):
#     """Train a new model with specified features and algorithm"""
#     try:
#         if dataset is None:
#             load_dataset()
#
#         if request.algorithm not in ALGORITHMS:
#             raise HTTPException(status_code=400, detail=f"Algorithm '{request.algorithm}' not supported")
#
#         # Map feature names to dataset columns
#         feature_mapping = {
#             "Pclass": "Pclass",
#             "Sex": "Sex_encoded",
#             "Age": "Age",
#             "Fare": "Fare",
#             "Embarked": "Embarked_encoded",
#             "Title": "Title_encoded",
#             "IsAlone": "IsAlone",
#             "Age_Class": "Age_Class"
#         }
#
#         feature_columns = [feature_mapping[f] for f in request.features if f in feature_mapping]
#
#         if not feature_columns:
#             raise HTTPException(status_code=400, detail="No valid features specified")
#
#         X = dataset[feature_columns]
#         y = dataset['Survived']
#
#         # Split data
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
#         # Create and train model
#         algo_class = ALGORITHMS[request.algorithm]
#         if request.algorithm == "random_forest":
#             model = algo_class(n_estimators=100, random_state=42)
#         elif request.algorithm == "svm":
#             model = algo_class(probability=True, random_state=42)
#         elif request.algorithm == "knn":
#             model = algo_class(n_neighbors=5)
#         else:
#             model = algo_class(random_state=42)
#
#         model.fit(X_train, y_train)
#
#         # Calculate accuracy
#         y_pred = model.predict(X_test)
#         accuracy = accuracy_score(y_test, y_pred)
#
#         # Generate unique model ID
#         model_id = f"custom_{request.model_name.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
#
#         # Store model
#         models[model_id] = model
#         model_metadata[model_id] = {
#             "id": model_id,
#             "name": request.model_name,
#             "algorithm": request.algorithm,
#             "features": request.features,
#             "accuracy": round(accuracy, 4),
#             "created_at": datetime.now().isoformat(),
#             "is_default": False
#         }
#
#         # Save model to disk
#         model_path = f"models/{model_id}.pkl"
#         os.makedirs("models", exist_ok=True)
#         joblib.dump(model, model_path)
#
#         return {
#             "message": f"Model '{request.model_name}' trained successfully",
#             "model_id": model_id,
#             "accuracy": accuracy,
#             "features_used": request.features
#         }
#
#     except Exception as e:
#         logger.error(f"Error training model: {e}")
#         raise HTTPException(status_code=500, detail=str(e))
#
#
# @app.delete("/api/models/{model_id}")
# async def delete_model(model_id: str):
#     """Delete a trained model"""
#     try:
#         if model_id not in models:
#             raise HTTPException(status_code=404, detail="Model not found")
#
#         # Don't allow deletion of default models
#         if model_metadata[model_id]["is_default"]:
#             raise HTTPException(status_code=400, detail="Cannot delete default models")
#
#         # Remove from memory
#         del models[model_id]
#         del model_metadata[model_id]
#
#         # Remove from disk
#         model_path = f"models/{model_id}.pkl"
#         if os.path.exists(model_path):
#             os.remove(model_path)
#
#         return {"message": f"Model '{model_id}' deleted successfully"}
#
#     except Exception as e:
#         logger.error(f"Error deleting model: {e}")
#         raise HTTPException(status_code=500, detail=str(e))
#
#
# @app.get("/api/models/{model_id}")
# async def get_model_details(model_id: str):
#     """Get details of a specific model"""
#     if model_id not in model_metadata:
#         raise HTTPException(status_code=404, detail="Model not found")
#
#     return model_metadata[model_id]
#
#
# if __name__ == "__main__":
#     import uvicorn
#
#     uvicorn.run(app, host="0.0.0.0", port=8001)
#
#

# Model Backend - FastAPI Service

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Titanic Model Backend", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Data models
class PassengerData(BaseModel):
    pclass: int  # 1, 2, or 3
    sex: str  # "male" or "female"
    age: Optional[float] = None  # 0-100
    sibsp: int = 0  # Number of siblings/spouses
    parch: int = 0  # Number of parents/children
    fare: float  # 0-500
    embarked: Optional[str] = None  # "C", "Q", or "S"
    title: Optional[str] = None  # Title from name
    cabin_letter: Optional[str] = None  # First letter of cabin (deck)


class PredictionRequest(BaseModel):
    passenger: PassengerData
    model_names: List[str]


class PredictionResponse(BaseModel):
    predictions: Dict[str, Dict[str, Any]]  # model_name -> {prediction, probability}


class TrainModelRequest(BaseModel):
    model_name: str
    algorithm: str  # "random_forest", "decision_tree", "knn", "svm", "logistic_regression", etc.
    features: List[str]


class ModelInfo(BaseModel):
    id: str
    name: str
    algorithm: str
    features: List[str]
    accuracy: float
    created_at: str
    is_default: bool


# Global variables
models = {}
model_metadata = {}
train_df = None
test_df = None
combined_data = None
feature_encoders = {}

# Default algorithms mapping
ALGORITHMS = {
    "random_forest": RandomForestClassifier,
    "decision_tree": DecisionTreeClassifier,
    "knn": KNeighborsClassifier,
    "svm": SVC,
    "logistic_regression": LogisticRegression,
    "perceptron": Perceptron,
    "sgd": SGDClassifier,
    "gaussian_nb": GaussianNB
}


def load_dataset():
    """Load and preprocess the Titanic dataset following notebook approach"""
    global train_df, test_df, combined_data, feature_encoders

    try:
        # Load the datasets
        train_df = pd.read_csv("data/train.csv")
        test_df = pd.read_csv("data/test.csv")

        # Store original indices
        train_df['original_index'] = train_df.index
        test_df['original_index'] = test_df.index

        # Combine datasets for preprocessing
        test_df['Survived'] = np.nan  # Add target column to test for combining
        combined_data = pd.concat([train_df, test_df], sort=False).reset_index(drop=True)

        # Feature engineering based on the notebook approach

        # Extract titles from names
        combined_data['Title'] = combined_data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)

        # Map titles to standardized categories
        title_mapping = {
            'Mr': 'Mr',
            'Miss': 'Miss',
            'Mrs': 'Mrs',
            'Master': 'Master',
            'Dr': 'Rare',
            'Rev': 'Rare',
            'Col': 'Rare',
            'Major': 'Rare',
            'Mlle': 'Miss',
            'Mme': 'Mrs',
            'Ms': 'Miss',
            'Lady': 'Rare',
            'Sir': 'Rare',
            'Capt': 'Rare',
            'the Countess': 'Rare',
            'Jonkheer': 'Rare',
            'Don': 'Rare'
        }
        combined_data['Title'] = combined_data['Title'].map(lambda x: title_mapping.get(x, 'Rare'))

        # Create family size feature
        combined_data['FamilySize'] = combined_data['SibSp'] + combined_data['Parch'] + 1

        # Create IsAlone feature
        combined_data['IsAlone'] = (combined_data['FamilySize'] == 1).astype(int)

        # Calculate median ages by title - FIXED APPROACH
        title_age_medians = combined_data.groupby('Title')['Age'].median().to_dict()

        # Fill missing ages using title medians
        for title, median_age in title_age_medians.items():
            combined_data.loc[(combined_data['Age'].isnull()) & (combined_data['Title'] == title), 'Age'] = median_age

        # Fill any remaining NaN with overall median
        overall_age_median = combined_data['Age'].median()
        combined_data['Age'].fillna(overall_age_median, inplace=True)

        # Create Age bins and convert to ordinal
        # First create the Age bands
        combined_data['AgeBand'] = pd.cut(combined_data['Age'], 5)
        # Then convert to numerical code
        combined_data['AgeBin'] = combined_data['AgeBand'].cat.codes

        # Create Age*Class interaction
        combined_data['Age*Class'] = combined_data['Age'] * combined_data['Pclass']

        # Process Embarked - fill missing values with most common
        combined_data['Embarked'].fillna(combined_data['Embarked'].mode()[0], inplace=True)

        # Process Fare - fill missing values with median by Pclass
        for pclass in [1, 2, 3]:
            pclass_fare_median = combined_data.loc[combined_data['Pclass'] == pclass, 'Fare'].median()
            combined_data.loc[
                (combined_data['Fare'].isnull()) & (combined_data['Pclass'] == pclass), 'Fare'] = pclass_fare_median

        # Create Fare bands and convert to ordinal
        combined_data['FareBand'] = pd.qcut(combined_data['Fare'], 4)
        combined_data['FareBin'] = combined_data['FareBand'].cat.codes

        # Create family size categories
        combined_data['FamilySizeGroup'] = pd.cut(combined_data['FamilySize'],
                                               bins=[0, 1, 4, 7, 11],
                                               labels=['Single', 'Small', 'Medium', 'Large'])
        combined_data['FamilySizeBin'] = combined_data['FamilySizeGroup'].cat.codes

        # Extract cabin letter (deck) from cabin
        combined_data['CabinLetter'] = combined_data['Cabin'].astype(str).str[0]
        combined_data.loc[combined_data['CabinLetter'] == 'n', 'CabinLetter'] = 'U'  # 'n' from 'nan' -> 'U' for unknown

        # Encode categorical variables
        le_sex = LabelEncoder()
        le_embarked = LabelEncoder()
        le_title = LabelEncoder()
        le_cabin = LabelEncoder()

        combined_data['Sex_encoded'] = le_sex.fit_transform(combined_data['Sex'])
        combined_data['Embarked_encoded'] = le_embarked.fit_transform(combined_data['Embarked'])
        combined_data['Title_encoded'] = le_title.fit_transform(combined_data['Title'])
        combined_data['Cabin_encoded'] = le_cabin.fit_transform(combined_data['CabinLetter'])

        # Store encoders
        feature_encoders = {
            'sex': le_sex,
            'embarked': le_embarked,
            'title': le_title,
            'cabin': le_cabin
        }

        # Re-split the combined data back to train and test
        train_df = combined_data.loc[combined_data['Survived'].notna()].copy()
        test_df = combined_data.loc[combined_data['Survived'].isna()].copy()

        logger.info(f"Datasets loaded and processed: Train: {len(train_df)} records, Test: {len(test_df)} records")
        return train_df, test_df, combined_data

    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise


def preprocess_passenger_data(passenger: PassengerData) -> np.ndarray:
    """Convert passenger data to model input format using notebook approach"""
    try:
        # Calculate family size
        family_size = passenger.sibsp + passenger.parch + 1

        # Create IsAlone feature
        is_alone = 1 if family_size == 1 else 0

        # Set default values for optional fields
        title = passenger.title if passenger.title else "Mr" if passenger.sex == "male" else "Miss"
        embarked = passenger.embarked if passenger.embarked else "S"
        cabin_letter = passenger.cabin_letter if passenger.cabin_letter else "U"

        # Encode categorical variables
        sex_encoded = feature_encoders['sex'].transform([passenger.sex])[0]
        embarked_encoded = feature_encoders['embarked'].transform([embarked])[0]
        title_encoded = feature_encoders['title'].transform([title])[0]
        cabin_encoded = feature_encoders['cabin'].transform([cabin_letter])[0]

        # Create Age*Class interaction
        age_class = passenger.age * passenger.pclass

        # Calculate age bin (approximate)
        if passenger.age < 16:
            age_bin = 0
        elif passenger.age < 32:
            age_bin = 1
        elif passenger.age < 48:
            age_bin = 2
        elif passenger.age < 64:
            age_bin = 3
        else:
            age_bin = 4

        # Calculate fare bin (approximate)
        if passenger.fare <= 7.91:
            fare_bin = 0
        elif passenger.fare <= 14.45:
            fare_bin = 1
        elif passenger.fare <= 31.0:
            fare_bin = 2
        else:
            fare_bin = 3

        # Calculate family size bin
        if family_size == 1:
            family_size_bin = 0  # Single
        elif family_size <= 4:
            family_size_bin = 1  # Small
        elif family_size <= 7:
            family_size_bin = 2  # Medium
        else:
            family_size_bin = 3  # Large

        # Return feature vector in the order expected by models
        features = [
            passenger.pclass,  # Pclass
            sex_encoded,  # Sex
            passenger.age,  # Age
            passenger.sibsp,  # SibSp
            passenger.parch,  # Parch
            passenger.fare,  # Fare
            embarked_encoded,  # Embarked
            title_encoded,  # Title
            family_size,  # FamilySize
            is_alone,  # IsAlone
            age_class,  # Age*Class
            cabin_encoded,  # Cabin (deck)
            age_bin,  # AgeBin
            fare_bin,  # FareBin
            family_size_bin  # FamilySizeBin
        ]

        return np.array(features).reshape(1, -1)

    except Exception as e:
        logger.error(f"Error preprocessing passenger data: {e}")
        raise


def train_default_models():
    """Train all default models on startup using notebook approach"""
    global models, model_metadata, train_df, test_df

    if train_df is None:
        load_dataset()

    # Define feature columns based on the notebook
    feature_columns = [
        'Pclass', 'Sex_encoded', 'Age', 'SibSp', 'Parch', 'Fare',
        'Embarked_encoded', 'Title_encoded', 'FamilySize',
        'IsAlone', 'Age*Class', 'Cabin_encoded',
        'AgeBin', 'FareBin', 'FamilySizeBin'
    ]

    X = train_df[feature_columns]
    y = train_df['Survived']

    # Feature scaling for better performance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Store the scaler for future use
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")

    # Define cross-validation
    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # Train each algorithm
    for algo_name, algo_class in ALGORITHMS.items():
        try:
            logger.info(f"Training {algo_name} model...")

            # Configure algorithm parameters based on notebook
            # Configure algorithm parameters based on notebook
            if algo_name == "random_forest":
                model = algo_class(n_estimators=100, criterion="gini",
                                   max_depth=5,
                                   min_samples_split=10, min_samples_leaf=1,
                                   max_features='sqrt', random_state=42)
            elif algo_name == "decision_tree":
                model = algo_class(criterion="gini", max_depth=5, min_samples_split=10, random_state=42)
            elif algo_name == "knn":
                model = algo_class(n_neighbors=5, weights="uniform", algorithm="auto", p=2)  # Use 5 neighbors
            elif algo_name == "svm":
                model = algo_class(kernel="linear", C=0.025, probability=True, random_state=42)  # Use linear kernel
            elif algo_name == "logistic_regression":
                model = algo_class(penalty="l2", C=0.1, solver="lbfgs", max_iter=1000, random_state=42)
            elif algo_name == "perceptron":
                model = algo_class(penalty="l2", alpha=0.0001, max_iter=1000, tol=1e-3, random_state=42)
            elif algo_name == "sgd":
                model = algo_class(loss="modified_huber", penalty="l2", max_iter=1000, tol=1e-3, random_state=42)
            elif algo_name == "gaussian_nb":
                model = algo_class()
            else:
                model = algo_class(random_state=42 if hasattr(algo_class, "random_state") else None)

            # Cross validation
            cv_scores = cross_val_score(model, X_scaled, y, cv=kfold, scoring="accuracy")
            cv_mean = np.mean(cv_scores)

            # Train final model on full training data
            model.fit(X_train, y_train)

            # Calculate accuracy on test set
            y_pred = model.predict(X_test)
            test_accuracy = accuracy_score(y_test, y_pred)

            # Store model
            model_id = f"default_{algo_name}"
            models[model_id] = model
            model_metadata[model_id] = {
                "id": model_id,
                "name": algo_name.replace("_", " ").title(),
                "algorithm": algo_name,
                "features": feature_columns,
                "accuracy": round(test_accuracy, 4),
                "cv_accuracy": round(cv_mean, 4),
                "created_at": datetime.now().isoformat(),
                "is_default": True
            }

            # Save model to disk
            model_path = f"models/{model_id}.pkl"
            joblib.dump(model, model_path)

            logger.info(f"Trained {algo_name} with accuracy: {test_accuracy:.4f}, CV accuracy: {cv_mean:.4f}")

        except Exception as e:
            logger.error(f"Error training {algo_name}: {e}")


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    logger.info("Starting Model Backend...")

    # Load existing models or train new ones
    if os.path.exists("models") and os.listdir("models") and any(
            f.endswith(".pkl") and f != "scaler.pkl" for f in os.listdir("models")):
        logger.info("Loading existing models from disk...")

        # Load datasets first
        load_dataset()

        for model_file in os.listdir("models"):
            if model_file.endswith(".pkl") and model_file != "scaler.pkl":
                model_id = model_file.replace(".pkl", "")
                try:
                    model = joblib.load(f"models/{model_file}")
                    models[model_id] = model

                    # We need to reconstruct metadata for loaded models
                    if model_id.startswith("default_"):
                        algo_name = model_id.replace("default_", "")
                        feature_columns = [
                            'Pclass', 'Sex_encoded', 'Age', 'SibSp', 'Parch', 'Fare',
                            'Embarked_encoded', 'Title_encoded', 'FamilySize',
                            'IsAlone', 'Age*Class', 'Cabin_encoded'
                        ]

                        model_metadata[model_id] = {
                            "id": model_id,
                            "name": algo_name.replace("_", " ").title(),
                            "algorithm": algo_name,
                            "features": feature_columns,
                            "accuracy": 0.0,  # We don't have this information
                            "created_at": datetime.now().isoformat(),
                            "is_default": True
                        }

                    logger.info(f"Loaded model: {model_id}")
                except Exception as e:
                    logger.error(f"Error loading model {model_id}: {e}")
    else:
        logger.info("No existing models found. Training default models...")
        train_default_models()


@app.get("/")
async def root():
    return {"message": "Titanic Model Backend API", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "models_loaded": len(models)}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_survival(request: PredictionRequest):
    """Make survival predictions using specified models"""
    try:
        # Ensure data is loaded
        if train_df is None:
            load_dataset()

        # Preprocess passenger data
        features = preprocess_passenger_data(request.passenger)

        # Load scaler and transform
        scaler_path = "models/scaler.pkl"
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            features = scaler.transform(features)

        predictions = {}

        for model_name in request.model_names:
            # Find model by name or ID
            model_id = None
            for mid, metadata in model_metadata.items():
                if metadata["name"].lower() == model_name.lower() or mid == model_name:
                    model_id = mid
                    break

            if model_id is None or model_id not in models:
                raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")

            model = models[model_id]

            # Make prediction
            prediction = model.predict(features)[0]

            # Get probability if available
            probability = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(features)[0]
                probability = {
                    "survived": float(proba[1]),
                    "died": float(proba[0])
                }

            predictions[model_name] = {
                "prediction": "Survived" if prediction == 1 else "Did not survive",
                "prediction_value": int(prediction),
                "probability": probability
            }

        return PredictionResponse(predictions=predictions)

    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/models", response_model=List[ModelInfo])
async def get_models():
    """Get list of all available models"""
    return list(model_metadata.values())


@app.get("/api/features")
async def get_features():
    """Get list of available features for training"""
    if train_df is None:
        load_dataset()

    features = [
        {"name": "Pclass", "description": "Passenger class (1st, 2nd, 3rd)"},
        {"name": "Sex", "description": "Gender (Male, Female)"},
        {"name": "Age", "description": "Age in years"},
        {"name": "SibSp", "description": "Number of siblings/spouses aboard"},
        {"name": "Parch", "description": "Number of parents/children aboard"},
        {"name": "Fare", "description": "Ticket fare"},
        {"name": "Embarked", "description": "Port of embarkation"},
        {"name": "Title", "description": "Title extracted from name"},
        {"name": "FamilySize", "description": "Total family members aboard including passenger"},
        {"name": "IsAlone", "description": "Whether passenger traveled alone"},
        {"name": "Age*Class", "description": "Age * Class interaction"},
        {"name": "CabinLetter", "description": "Deck information from cabin"}
    ]

    return {"features": features}


@app.post("/api/train")
async def train_model(request: TrainModelRequest):
    """Train a new model with specified features and algorithm"""
    try:
        if train_df is None:
            load_dataset()

        if request.algorithm not in ALGORITHMS:
            raise HTTPException(status_code=400, detail=f"Algorithm '{request.algorithm}' not supported")

        # Map feature names to dataset columns
        feature_mapping = {
            "Pclass": "Pclass",
            "Sex": "Sex_encoded",
            "Age": "Age",
            "SibSp": "SibSp",
            "Parch": "Parch",
            "Fare": "Fare",
            "Embarked": "Embarked_encoded",
            "Title": "Title_encoded",
            "FamilySize": "FamilySize",
            "IsAlone": "IsAlone",
            "Age*Class": "Age*Class",
            "CabinLetter": "Cabin_encoded",
            "AgeBin": "AgeBin",
            "FareBin": "FareBin",
            "FamilySizeBin": "FamilySizeBin"
        }

        feature_columns = [feature_mapping[f] for f in request.features if f in feature_mapping]

        if not feature_columns:
            raise HTTPException(status_code=400, detail="No valid features specified")

        X = train_df[feature_columns]
        y = train_df['Survived']

        # Feature scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        # Define cross-validation
        kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

        # Create and train model
        algo_class = ALGORITHMS[request.algorithm]
        if request.algorithm == "random_forest":
            model = algo_class(n_estimators=100, criterion="gini", max_depth=None, min_samples_split=2,
                               min_samples_leaf=1, random_state=42)
        elif request.algorithm == "decision_tree":
            model = algo_class(criterion="gini", max_depth=None, random_state=42)
        elif request.algorithm == "svm":
            model = algo_class(kernel="rbf", gamma="auto", C=1.0, probability=True, random_state=42)
        elif request.algorithm == "knn":
            model = algo_class(n_neighbors=3, weights="uniform", algorithm="auto", p=2)
        elif request.algorithm == "logistic_regression":
            model = algo_class(penalty="l2", solver="lbfgs", max_iter=1000, random_state=42)
        elif request.algorithm == "perceptron":
            model = algo_class(penalty="l2", alpha=0.0001, max_iter=1000, tol=1e-3, random_state=42)
        elif request.algorithm == "sgd":
            model = algo_class(loss="modified_huber", penalty="l2", max_iter=1000, tol=1e-3, random_state=42)
        elif request.algorithm == "gaussian_nb":
            model = algo_class()
        else:
            model = algo_class(random_state=42 if hasattr(algo_class, "random_state") else None)

        # Cross validation
        cv_scores = cross_val_score(model, X_scaled, y, cv=kfold, scoring="accuracy")
        cv_mean = np.mean(cv_scores)

        # Train final model
        model.fit(X_train, y_train)

        # Calculate accuracy
        y_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)

        # Generate unique model ID
        model_id = f"custom_{request.model_name.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Store model
        models[model_id] = model
        model_metadata[model_id] = {
            "id": model_id,
            "name": request.model_name,
            "algorithm": request.algorithm,
            "features": request.features,
            "accuracy": round(test_accuracy, 4),
            "cv_accuracy": round(cv_mean, 4),
            "created_at": datetime.now().isoformat(),
            "is_default": False
        }

        # Save model and scaler to disk
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, f"models/{model_id}.pkl")
        joblib.dump(scaler, f"models/{model_id}_scaler.pkl")

        return {
            "message": f"Model '{request.model_name}' trained successfully",
            "model_id": model_id,
            "accuracy": test_accuracy,
            "cv_accuracy": cv_mean,
            "features_used": request.features
        }

    except Exception as e:
        logger.error(f"Error training model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/models/{model_id}")
async def delete_model(model_id: str):
    """Delete a trained model"""
    try:
        if model_id not in models:
            raise HTTPException(status_code=404, detail="Model not found")

        # Don't allow deletion of default models
        if model_metadata[model_id]["is_default"]:
            raise HTTPException(status_code=400, detail="Cannot delete default models")

        # Remove from memory
        del models[model_id]
        del model_metadata[model_id]

        # Remove from disk
        model_path = f"models/{model_id}.pkl"
        scaler_path = f"models/{model_id}_scaler.pkl"

        if os.path.exists(model_path):
            os.remove(model_path)

        if os.path.exists(scaler_path):
            os.remove(scaler_path)

        return {"message": f"Model '{model_id}' deleted successfully"}

    except Exception as e:
        logger.error(f"Error deleting model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/models/{model_id}")
async def get_model_details(model_id: str):
    """Get details of a specific model"""
    if model_id not in model_metadata:
        raise HTTPException(status_code=404, detail="Model not found")

    return model_metadata[model_id]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=5001)