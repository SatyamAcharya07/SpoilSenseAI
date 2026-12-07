# SpoilSenseAI 🍎

### AI-Powered Food Spoilage Prediction & Supply Chain Intelligence

SpoilSenseAI is a machine learning-based application designed to estimate the remaining shelf life of perishable food shipments. It helps identify shipments that may require urgent attention by analyzing environmental and transportation-related conditions.

The project combines machine learning and an interactive Streamlit dashboard to support better food storage, transportation, and inventory decisions.

## 🎯 Project Objectives

- Predict the remaining shelf life of perishable food shipments.
- Analyze environmental and logistical factors affecting food quality.
- Identify shipments that may require immediate attention.
- Simulate changes in transportation and environmental conditions.
- Provide an interactive dashboard for exploring predictions.

## ✨ Key Features

- **Shelf-Life Prediction:** Estimates the remaining shelf life of food shipments using a regression model.
- **Shipment Analysis:** Analyzes shipment-related data and conditions.
- **What-If Simulation:** Allows users to explore how changing conditions can affect predictions.
- **Shipment Prioritization:** Helps identify shipments based on their estimated urgency.
- **Interactive Dashboard:** Provides a user-friendly interface built with Streamlit.
- **Model Evaluation:** Evaluates prediction performance using MAE and RMSE.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Plotly | Data visualization |
| Streamlit | Interactive dashboard |

## 📊 Dataset & Model

The project uses shipment-related data to estimate the target variable:

**Target Variable:** `Remaining_Shelf_Life_Hours`

Dataset preprocessing includes:
- Data cleaning and duplicate removal.
- Data preparation for model training.
- Feature and target separation.
- Training and evaluation.

### Model Performance

The current model evaluation produced the following results:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 7.7065 hours |
| Root Mean Squared Error (RMSE) | 14.8130 hours |

These results represent the current evaluation on the project dataset. They should not be interpreted as experimentally validated real-world food safety measurements.

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/SatyamAcharya07/SpoilSenseAI.git
```

### 2. Navigate to the Project Directory

```bash
cd SpoilSenseAI
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📁 Project Structure

```text
SpoilSenseAI/
│
├── data/
│   └── raw/
│
├── docs/
│
├── notebooks/
│
├── app.py
├── model.pkl
├── notebook.ipynb
├── requirements.txt
└── README.md
```

## 🔮 Future Improvements

- Integrate real-time IoT temperature and humidity monitoring.
- Explore more advanced machine learning models.
- Improve prediction accuracy through better feature engineering.
- Integrate real-world food storage and transportation datasets.
- Deploy the application for public access.
- Develop automated alerts for high-risk shipments.

## ⚠️ Disclaimer

SpoilSenseAI is an experimental machine learning project intended for educational and decision-support purposes. Its predictions should not be treated as a substitute for laboratory testing, food safety standards, or professional food quality assessments.

## 👨‍💻 Author

**Satyam Acharya**

- GitHub: [@SatyamAcharya07](https://github.com/SatyamAcharya07)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/satyam-acharya-9a1abb431)

---

⭐ If you find this project interesting, consider giving the repository a star!