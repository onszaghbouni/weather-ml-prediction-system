🌦️ Weather ML Prediction System
📌 Overview

This project is an end-to-end Machine Learning pipeline for weather data analysis, visualization, and prediction.
It covers data preprocessing, exploratory data analysis (EDA), regression model training, feature scaling, visualization generation, and a Python application that uses the trained model to make predictions.

📂 Project Structure
.
├── data/
│   └── weather.csv
│
├── src/
│   ├── train/
│   │   ├── weather_regression.py
│   │   └── weather_scaler.pkl
│   ├── models/
│   │   └── weather_model.pkl
│   ├── visualize/
│   │   ├── weather_visualization.py
│   │   ├── plot_weather_distribution.png
│   │   ├── plot_weather_heatmap.png
│   │   └── plot_weather_scatter.png
│   └── app/
│       └── weather_app.py
│
├── README.md
└── requirements.txt

📊 Dataset

The project uses a weather dataset containing variables such as:

Temperature

Humidity

Wind speed

Pressure

Weather conditions

The dataset is used for cleaning, exploration, visualization, and model training.

🔍 Exploratory Data Analysis (EDA)

The EDA includes:

Distribution plots

Correlation heatmap

Scatter plots showing relationships between variables

Generated plots are available in src/visualize/.

🤖 Machine Learning Model

The regression model predicts weather-related outputs (ex: temperature) using:

Data scaling (saved as weather_scaler.pkl)

A regression model (saved as weather_model.pkl)

You can retrain the model with:

python src/train/weather_regression.py

💻 Weather Prediction App

The app uses the trained model and scaler to make predictions based on user input.

Run the app with:

python src/app/weather_app.py

▶️ Installation & Usage

Clone the repository:

git clone https://github.com/<your-username>/weather-ml-prediction-system
cd weather-ml-prediction-system


Install dependencies:

pip install -r requirements.txt


Run training:

python src/train/weather_regression.py


Run the app:

python src/app/weather_app.py

📦 Requirements

All dependencies are listed in requirements.txt.
If you need, I can generate the file for you.

📜 License

MIT License.

✨ Author

Ons Zaghbouni
