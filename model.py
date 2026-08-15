import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# LOAD DATA

df = pd.read_csv("data/student-mat.csv")


# TARGET

df["final_marks"] = df["G3"]

df["result"] = df["G3"].apply(
    lambda x: 1 if x >= 10 else 0
)


# FEATURES

selected_features = [

    "G1",
    "G2",
    "studytime",
    "failures",
    "absences",
    "traveltime",
    "freetime",
    "goout",
    "health"

]


df = df[
    selected_features +
    ["final_marks","result"]
]


X = df[selected_features]

y_marks = df["final_marks"]

y_result = df["result"]



# SCALE

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)



# TRAIN TEST

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y_result,
    test_size=0.2,
    random_state=42
)



# REGRESSION

reg_model = LinearRegression()

reg_model.fit(
    X_train,
    y_marks.loc[y_train.index]
)



# DATASET INFO

dataset_info = {

"Records":len(df),

"Features":len(selected_features),

"Train/Test Split":"80/20"

}



def predict_student(input_data):


    scaled = scaler.transform(
        [input_data]
    )


    marks = reg_model.predict(
        scaled
    )[0]


    return round(
        max(0,min(marks,20)),
        2
    )



def run_models(input_data):


    scaled = scaler.transform(
        [input_data]
    )


    models={

    "Logistic Regression":
    LogisticRegression(max_iter=1000),

    "Decision Tree":
    DecisionTreeClassifier(),

    "Naive Bayes":
    GaussianNB(),

    "KNN":
    KNeighborsClassifier(),

    "Random Forest":
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    }



    metrics={}


    for name,model in models.items():


        model.fit(
            X_train,
            y_train
        )


        pred=model.predict(
            X_test
        )


        metrics[name]={

        "Accuracy":
        accuracy_score(
            y_test,
            pred
        ),

        "Precision":
        precision_score(
            y_test,
            pred
        ),

        "Recall":
        recall_score(
            y_test,
            pred
        ),

        "F1 Score":
        f1_score(
            y_test,
            pred
        ),

        "Confusion Matrix":
        confusion_matrix(
            y_test,
            pred
        )

        }



    # FEATURE IMPORTANCE

    rf=models["Random Forest"]


    importance=pd.DataFrame({

    "Feature":
    selected_features,

    "Importance":
    rf.feature_importances_

    })


    return metrics,importance


def get_dataset_info():

    return dataset_info