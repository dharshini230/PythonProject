The Diabetes Prediction Web Application is an interactive, user-friendly tool that predicts whether a person is at risk of diabetes based on various health parameters. The application uses machine learning algorithms to analyze input features such as glucose level, blood pressure, BMI, age, and more, and provides an accurate prediction of diabetes risk.

This project allows users to:

Input their personal health data via an interactive web interface.

Get immediate predictions of diabetes risk.

Understand how changes in health parameters may affect their risk.
The backend uses a Support Vector Machine (SVM) model trained on a diabetes dataset, and a StandardScaler is applied for feature scaling to improve model accuracy. The model and scaler are serialized using pickle, enabling seamless deployment.

The project is deployed as a Streamlit web application, making it accessible via any web browser without requiring users to install complex libraries.
