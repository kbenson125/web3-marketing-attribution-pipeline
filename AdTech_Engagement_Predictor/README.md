# AdTech Engagement Predictor: Web3 Marketing Pipeline

An end-to-end Machine Learning pipeline designed to predict the success of Web3 marketing campaigns. This project automates the transition from raw programmatic ad data (Spend, Clicks, Source) to actionable engagement predictions (Token Claim Success).

## 🚀 Business Use Case
In the Web2-to-Web3 transition, attribution is often fragmented. This tool allows AdOps teams to simulate campaign performance before deploying budget. By identifying "High Engagement" segments (based on Token Claim Rates) with **90% accuracy**, the pipeline helps minimize wasted ad spend and maximize ROI on platforms like TikTok, Facebook, and Google Ads.

## 🛠️ Technical Stack
* **Language:** Python 3.14
* **ML Framework:** Scikit-Learn (Random Forest Classifier)
* **Data Engineering:** Pandas, NumPy
* **Preprocessing:** StandardScaler, OneHotEncoder, Scikit-Learn Pipelines
* **Deployment:** Joblib for model serialization

## 📊 Model Evaluation & Performance
The model was trained using a balanced dataset (median-thresholding) to ensure robust classification across all marketing sources.

### **Classification Report**
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **0 (Low Engagement)** | 0.89 | 0.91 | 0.90 | 250 |
| **1 (High Engagement)** | 0.91 | 0.89 | 0.90 | 250 |
| **Accuracy** | | | **0.90** | **500** |

### **Confusion Matrix**
| | Predicted Low | Predicted High |
| :--- | :---: | :---: |
| **Actual Low** | 227 | 23 |
| **Actual High** | 28 | 222 |

## 📂 Project Structure
* `main.py`: The entry point to run the entire pipeline (Train -> Evaluate -> Predict).
* `scripts/train_model.py`: Handles ETL, feature engineering, and model training.
* `scripts/evaluate_model.py`: Generates performance metrics and confusion matrices.
* `scripts/predict.py`: Interactive inference script for "What-If" scenario testing.
* `models/`: Stores the serialized `.pkl` model pipeline.
* `data/`: Contains processed training datasets.

## ⚙️ Setup & Usage
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/kbenson125/web3-marketing-attribution-pipeline.git](https://github.com/kbenson125/web3-marketing-attribution-pipeline.git)
   cd web3-marketing-attribution-pipeline
