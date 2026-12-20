# Energy Intelligence Twin

### Predict. Visualize. Optimize.

An AI-powered energy intelligence platform designed to help residential, commercial and industrial buildings understand, forecast and optimize their electricity consumption through machine learning, interactive analytics and digital twin technology.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-017CEE?style=for-the-badge)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

---

## Overview

Energy Intelligence Twin bridges the gap between traditional energy monitoring and predictive energy management.

The platform combines historical electricity consumption data, machine learning models, appliance-level analytics and interactive building visualization to provide actionable insights into energy usage, operational costs and potential energy savings.
## Dashboard Preview

### Energy Consumption Forecasting

ML-powered energy forecasting with peak consumption analysis and estimated electricity costs.

![Energy Forecast](screenshots/forecast.png)

### Interactive 3D Digital Twin

Interactive building visualization with room-level energy estimates and energy intensity indicators.

![Digital Twin](screenshots/digital-twin.png)

### Room-Level Energy Analytics

Detailed equipment-level consumption breakdown, estimated operating costs and energy distribution visualization.

![Room Inspector](screenshots/room-inspector.png)

---
## Key Features

### Energy Consumption Forecasting
- Machine learning-based hourly electricity consumption prediction.
- 24-hour energy consumption forecasting.
- Historical consumption pattern analysis.
- Time-based and lag-based feature engineering.

### Electricity Cost Estimation
- Dynamic electricity tariff configuration.
- Predicted daily electricity expenditure.
- Consumption-based financial insights.
- Support for multiple building configurations.

### Appliance Explorer
- Appliance-level energy consumption analysis.
- Estimated monthly operating costs.
- Identification of energy-intensive appliances.
- Interactive appliance inventory.

### Building Digital Twin
- Interactive digital representation of building environments.
- Visualization of appliance placement.
- Building-specific energy analysis.
- Configurable building types and floor areas.

### Intelligent Energy Recommendations
- Data-driven energy-saving recommendations.
- Identification of inefficient consumption patterns.
- Suggestions for reducing electricity expenditure.
- Support for informed energy management decisions.

---

## Machine Learning Architecture

The forecasting pipeline uses historical electricity consumption data and engineered temporal features to predict future energy demand.

```text
Historical Energy Consumption Data
                |
                v
     Data Preprocessing
                |
                v
      Feature Engineering
                |
                v
   Machine Learning Models
   Random Forest / XGBoost
                |
                v
       Model Evaluation
                |
                v
     Energy Forecasting
                |
                v
    Streamlit Dashboard
                |
     +----------+----------+
     |          |          |
  Forecast   Appliance   Digital
  & Costs    Explorer     Twin
                |
                v
     Energy Recommendations
```

## Feature Engineering

The forecasting model incorporates the following features:

| Feature | Description |
|---|---|
| Hour | Hour of the day |
| Day of Week | Weekly consumption patterns |
| Month | Monthly consumption patterns |
| Is Weekend | Weekend consumption behavior |
| Previous Hour | Consumption during the previous hour |
| Previous 2 Hours | Consumption two hours earlier |
| Previous 24 Hours | Consumption at the corresponding previous-day hour |
| Rolling 24-Hour Average | Recent consumption trends |

## Dataset

| Parameter | Value |
|---|---:|
| Original Records | 6,553 |
| Processed Records | 6,529 |
| Training Samples | 4,570 |
| Validation Samples | 979 |
| Testing Samples | 980 |
| Forecast Horizon | 24 Hours |

The dataset is split chronologically to preserve the temporal nature of electricity consumption and reduce data leakage.

## Model Performance

The selected Random Forest model achieved the following recorded results:

| Evaluation Metric | Validation Set | Test Set |
|---|---:|---:|
| Mean Absolute Error (MAE) | 3.5540 | 3.2507 |
| Root Mean Squared Error (RMSE) | 5.2765 | 4.9588 |

Random Forest and XGBoost were explored during model development and evaluation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost, Random Forest |
| Data Processing | Pandas, NumPy |
| Application Framework | Streamlit |
| Model Serialization | Joblib |
| Visualization | Interactive charts and building visualization |
| Version Control | Git, GitHub |

## Supported Building Types

- Residential
- Commercial Offices
- Educational Institutions
- Hospitals
- Retail Spaces
- Hotels
- Industrial Facilities

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/A4M3R/energy-intelligence-twin.git
cd energy-intelligence-twin
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
streamlit run app.py
```

The application will be accessible locally at:

```text
http://localhost:8501
```

## Potential Applications

- Smart building energy management
- Commercial electricity cost optimization
- Industrial energy monitoring
- Residential energy planning
- Sustainability and energy efficiency initiatives
- Predictive facility management

## Future Roadmap

- Real-time IoT and smart meter integration.
- Automated floor plan interpretation.
- Advanced 3D building digital twins.
- Appliance-level anomaly detection.
- Automated energy optimization strategies.
- Cloud deployment and multi-building management.
- Carbon footprint estimation.
- Enterprise energy management capabilities.

## Project Vision

The long-term vision of Energy Intelligence Twin is to evolve into a scalable energy intelligence platform that enables organizations to reduce operational expenditure, improve energy efficiency and make informed sustainability decisions through artificial intelligence.

## Author

**Ahmer Parvez**

Computer Science Engineering — Artificial Intelligence & Machine Learning

GITAM University, Hyderabad

[GitHub](https://github.com/A4M3R) |
[LinkedIn](https://www.linkedin.com/in/ahmerdev/)

---

**Energy Intelligence Twin — Transforming energy data into actionable intelligence.**
