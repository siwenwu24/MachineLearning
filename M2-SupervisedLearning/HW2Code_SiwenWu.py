import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge, Lasso


# ===================== Function to perform KFold cross-validation and hyperparameter tuning =====================

def perform_kfold_search(X, y, model, param_grid, n_splits=5):
    """Perform K-Fold cross-validation and hyperparameter tuning.
    Args:
    - X: Features.
    - y: Target labels.
    - model: The model to train.
    - param_grid: Hyperparameter grid for tuning.
    - n_splits: Number of K-Folds (default 5).
    Returns:
    - best_estimator: The best model found after tuning.
    - best_params: The best hyperparameters found.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)  # K-Fold cross-validation
    # Use GridSearchCV for hyperparameter search
    search = GridSearchCV(model, param_grid, cv=kf,
                          scoring='f1_weighted' if isinstance(model, LogisticRegression) else 'neg_mean_squared_error')
    search.fit(X, y)  # Fit the model
    return search.best_estimator_, search.best_params_  # Return best model and parameters


# ===================== Function to evaluate classification models =====================

def evaluate_classification_model(name, best_model, X_test, y_test):
    """Evaluate classification model and print performance metrics.
    Args:
    - name: Name of the model.
    - best_model: The trained model.
    - X_test: Test data (features).
    - y_test: Test data (labels).
    """
    print(f"\n{name} Model Performance:")
    y_pred = best_model.predict(X_test)  # Make predictions on the test set

    # Print classification report (Precision, Recall, F1-Score)
    print(classification_report(y_test, y_pred))

    # Print and visualize the confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{name} Confusion Matrix')
    plt.show()


# ===================== Function to evaluate regression models =====================

def evaluate_regression_model(name, best_model, X_test, y_test):
    """Evaluate regression model and print performance metrics.
    Args:
    - name: Name of the model.
    - best_model: The trained model.
    - X_test: Test data (features).
    - y_test: Test data (labels).
    """
    print(f"\n{name} Model Performance:")
    y_pred = best_model.predict(X_test)  # Make predictions on the test set

    # Calculate and print Mean Squared Error (MSE)
    mse = mean_squared_error(y_test, y_pred)
    print(f'MSE for {name}: {mse}')

    # Plot scatter plot to show prediction vs true values
    plt.scatter(y_test, y_pred)
    plt.title(f'{name} Scatter Plot')
    plt.xlabel('True Values')
    plt.ylabel('Predicted Values')
    plt.show()


# ===================== Classification Task =====================

def classification_task(X_train, X_test, y_train, y_test):
    """Perform classification task, including hyperparameter tuning and model evaluation.
    Args:
    - X_train: Training data (features).
    - X_test: Test data (features).
    - y_train: Training data (labels).
    - y_test: Test data (labels).
    """
    # Define classification models and hyperparameters
    # Define classification models and hyperparameters
    classifiers = {
        'Logistic Regression': (LogisticRegression(max_iter=1000), {'C': [0.01, 0.1, 1, 10, 100]}),
        'SVM': (SVC(), {'C': [0.1, 1, 10, 100], 'kernel': ['linear', 'rbf'], 'gamma': [0.0001, 0.001, 0.01, 0.1]}),
        'Decision Tree': (DecisionTreeClassifier(), {'max_depth': [5, 10, 20], 'min_samples_split': [2, 5, 10]}),
        'MLP': (MLPClassifier(max_iter=3000, learning_rate_init=0.001, early_stopping=True),
                {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.001]}),
        'Random Forest': (RandomForestClassifier(), {'n_estimators': [50, 100, 200], 'max_depth': [10, 20, 30]})
    }

    # Loop through each model and perform hyperparameter tuning
    for name, (model, param_grid) in classifiers.items():
        print(f"\nTraining {name}...")
        best_model, best_params = perform_kfold_search(X_train, y_train, model, param_grid)
        print(f"Best Parameters for {name}: {best_params}")
        # Evaluate the model on the test set
        evaluate_classification_model(name, best_model, X_test, y_test)


# ===================== Regression Task =====================

def regression_task(X_train, X_test, y_train, y_test):
    """Perform regression task, including hyperparameter tuning and model evaluation.
    Args:
    - X_train: Training data (features).
    - X_test: Test data (features).
    - y_train: Training data (labels).
    - y_test: Test data (labels).
    """
    # Define regression models and hyperparameters
    regressors = {
        'Linear Regression': (LinearRegression(), {}),
        'Ridge Regression': (Ridge(), {'alpha': [0.01, 0.1, 1, 10, 100]}),
        'Lasso Regression': (Lasso(), {'alpha': [0.01, 0.1, 1, 10, 100]}),
        'SVM': (SVR(), {'C': [0.01, 0.1, 1, 10, 100],
                        'kernel': ['linear', 'rbf', 'poly'],
                        'gamma': [0.0001, 0.001, 0.01, 0.1],
                        'epsilon': [0.1, 0.2, 0.5],
                        'degree': [2, 3, 4]}),  # Only relevant for polynomial kernel
        'Decision Tree': (DecisionTreeRegressor(), {
            'max_depth': [5, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['auto', 'sqrt', 'log2']}),
        'MLP': (MLPRegressor(max_iter=3000, early_stopping=True), {
            'hidden_layer_sizes': [(50,), (100,), (50, 50)],
            'alpha': [0.0001, 0.001],
            'solver': ['adam', 'lbfgs', 'sgd'],
            'learning_rate': ['constant', 'adaptive'],
            'activation': ['relu', 'tanh']}),
        'Random Forest': (RandomForestRegressor(), {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [10, 20, 30, 40],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'bootstrap': [True, False]})
    }

    # Loop through each model and perform hyperparameter tuning
    for name, (model, param_grid) in regressors.items():
        print(f"\nTraining {name}...")
        best_model, best_params = perform_kfold_search(X_train, y_train, model, param_grid)
        print(f"Best Parameters for {name}: {best_params}")
        # Evaluate the model on the test set
        evaluate_regression_model(name, best_model, X_test, y_test)


# ===================== Load Data Functions =====================

def load_classification_data():
    """Load and process image classification data."""
    data_dir = 'classification_dataset'
    categories = ['apple', 'banana']  

    data = []
    labels = []

    for category in categories:
        folder_path = os.path.join(data_dir, category)
        label = categories.index(category)

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img_array = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img_array is None:
                print(f"Warning: Image at {img_path} could not be loaded.")
                continue

            img_resized = cv2.resize(img_array, (50, 50))  # Resize image to 50x50 pixels
            img_flattened = img_resized.flatten()  # Flatten the image to a 1D array

            data.append(img_flattened)  # Add flattened image data to list
            labels.append(label)

    data = np.array(data)  # Convert list to NumPy array
    labels = np.array(labels)

    return data, labels



def load_regression_data():
    """Load regression data from CSV file."""
    data_file = 'regression_dataset/house_price.csv'  # Path to CSV file
    df = pd.read_csv(data_file)  # Load CSV into a DataFrame
    # One-hot encode categorical columns
    df = pd.get_dummies(df, columns=['Neighborhood_Quality'], drop_first=True)
    X = df.drop(columns=['House_Price'])  # Features
    y = df['House_Price']  # Target variable (selling price)
    return X, y


# ===================== Main Program =====================

if __name__ == "__main__":

    # Load regression data and split into training and test sets
    X_reg, y_reg = load_regression_data()
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    # Load classification data and split into training and test sets
    X_class, y_class = load_classification_data()
    X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(X_class, y_class, test_size=0.2,
                                                                                random_state=42)

    # Run regression task
    regression_task(X_train_reg, X_test_reg, y_train_reg, y_test_reg)

    # Run classification task
    classification_task(X_train_class, X_test_class, y_train_class, y_test_class)




