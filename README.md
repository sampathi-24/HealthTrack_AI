# HealthTrack AI – AI-Powered Symptom Analysis

HealthTrack AI is a machine learning project that analyzes user-entered symptoms and suggests possible health conditions using a Logistic Regression classifier.

The application uses Natural Language Processing (NLP), TF-IDF text vectorization, and a Streamlit interface to display the top three predicted conditions with their model scores.

**Important:** This project is an educational demonstration using a small synthetic dataset. It is not medically validated and must not be used for diagnosis or treatment decisions.

## Features

- Enter symptoms through an interactive Streamlit interface.
- Convert symptom descriptions into numerical features using TF-IDF.
- Predict potential conditions using Logistic Regression.
- Display the top three predicted conditions.
- Compare model scores using a bar chart.
- Save prediction results to a CSV file.
- Handle empty symptom inputs.
- Include medical safety disclaimers.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Joblib
- Pytest

## Project Structure

```text
HealthTrack_AI/
│
├── data/
│   └── symptoms_dataset.csv
│
├── models/
│   ├── symptom_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── saved_results/
│   └── prediction_results.csv
│
├── screenshots/
│   ├── home_page.png
│   ├── model_score.png
│   └── prediction_results.png
│
├── src/
│   ├── create_dataset.py
│   ├── predict.py
│   ├── train_model.py
│   └── __init__.py
│
├── tests/
│   └── test_prediction.py
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
└── AI_USAGE_DISCLOSURE.md
```

## Dataset

The project uses a small synthetic symptom dataset for educational and demonstration purposes.

- Total records: 96
- Total columns: 2
- Unique conditions: 12
- Input column: `symptoms`
- Target column: `condition`

The dataset is not a clinical dataset and does not represent real-world medical evidence.

## Machine Learning Workflow

1. Load the symptom dataset using Pandas.
2. Separate symptom descriptions and condition labels.
3. Split the dataset into training and testing sets (75% and 25%).
4. Apply TF-IDF vectorization with unigrams and bigrams.
5. Train a Logistic Regression classifier.
6. Evaluate the model using accuracy and a classification report.
7. Save the trained model and vectorizer using Joblib.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/HealthTrack_AI.git
cd HealthTrack_AI
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

Enter symptoms and click **Predict Conditions** to view the results.

## Train the Machine Learning Model

To retrain the model using the dataset:

```bash
python -m src.train_model
```

The trained model and TF-IDF vectorizer are saved in the `models/` directory.

## Run Tests

Execute the test suite:

```bash
python -m pytest -v
```
## Example Input and Output

### Sample Input

```text
fever, headache, body aches, fatigue
```

### Sample Prediction Output

| Rank | Suggested Condition | Model Score |
|---|---|---:|
| 1 | Flu-like Illness | 28.91% |
| 2 | Migraine | 7.61% |
| 3 | Sinusitis | 7.07% |

The application displays the three highest-scoring conditions returned by the Logistic Regression classifier.

**Note:** These scores represent classifier outputs. They are not calibrated medical probabilities and should not be interpreted as the likelihood of having a particular disease. The application is for educational demonstration only.
## Application Screenshots

### Home Page

![HealthTrack AI Home Page](screenshots/home_page.png)

### Prediction Results

![Prediction Results](screenshots/prediction_results.png)

### Model Score Comparison

![Model Score Comparison](screenshots/model_score.png)

## Saving Prediction Results

The application allows users to save prediction results in:

```text
saved_results/prediction_results.csv
```

The CSV contains the timestamp, submitted symptoms, predicted condition, and model score.

Generated prediction records are excluded from Git tracking.

## Limitations

- Uses a small synthetic dataset.
- Predictions depend on the patterns present in the training data.
- Model scores are not calibrated medical probabilities.
- The model has not been clinically validated.
- Results must not be used for diagnosis, treatment, or emergency decisions.

## Future Improvements

- Expand the dataset with suitable, validated data.
- Explore additional machine learning models.
- Improve text preprocessing and symptom handling.
- Add model comparison and evaluation visualizations.
- Improve the user interface and reporting features.

## Disclaimer

HealthTrack AI is developed for educational and demonstration purposes only. It does not provide medical advice, diagnosis, or treatment recommendations. Consult a qualified healthcare professional for medical concerns.

---

**Developed as a Machine Learning Project – HealthTrack AI**

## AI Usage Disclosure

### AI Tools Used

**ChatGPT (OpenAI)** was used as an AI-assisted development tool during this project.

### Areas Where AI Assistance Was Used

- Project planning and implementation guidance.
- Reviewing Python code and suggesting improvements.
- Understanding TF-IDF vectorization and Logistic Regression.
- Debugging assistance and error-handling suggestions.
- Reviewing automated tests.
- Preparing project documentation and README content.

### Developer Contributions

The developer:
- Developed and organized the project files.
- Implemented the Streamlit application and machine learning workflow.
- Executed the application and tested its functionality.
- Reviewed AI-generated suggestions and applied relevant changes.
- Verified the prediction functionality and automated tests.

### Verification

The project was tested using:

```bash
python -m pytest -v
```

**Test result:** 2 tests passed.

The Streamlit application was also launched locally and its functionality was checked.

### Transparency

AI tools supported the development process. Their suggestions were reviewed and verified against the actual project implementation. The developer is responsible for understanding, maintaining, and explaining the submitted code.