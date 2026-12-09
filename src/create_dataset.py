
import pandas as pd
from pathlib import Path


def create_dataset():

    dataset = {

        "Common Cold": [
            "sneezing runny nose mild cough sore throat",
            "blocked nose sneezing nasal discharge",
            "runny nose cough throat irritation",
            "nasal congestion sneezing headache",
            "sore throat sneezing coughing",
            "watery nose nasal congestion mild fever",
            "frequent sneezing runny nose",
            "mild cough blocked nose and low fever"
        ],

        "Flu-like Illness": [
            "fever chills body aches fatigue",
            "high temperature headache muscle pain",
            "fever weakness chills tiredness",
            "body pain fever headache",
            "chills muscle aches fever",
            "fever tiredness sweating headache",
            "weakness body aches chills",
            "fever headache body discomfort"
        ],

        "Allergic Rhinitis": [
            "sneezing itchy eyes runny nose",
            "watery eyes nasal itching sneezing",
            "itchy nose sneezing watery eyes",
            "runny nose itchy throat sneezing",
            "nasal irritation watery eyes",
            "frequent sneezing itchy nose",
            "clear nasal discharge itchy eyes",
            "itchy throat nasal congestion"
        ],

        "Migraine": [
            "severe headache nausea light sensitivity",
            "one sided headache vomiting",
            "throbbing head pain nausea dizziness",
            "headache sound light sensitivity",
            "intense headache nausea visual disturbance",
            "pulsating headache light sensitivity",
            "head pain nausea vomiting",
            "severe headache light sensitivity"
        ],

        "Tension Headache": [
            "head pressure neck tension headache",
            "tight feeling around head neck pain",
            "forehead pressure shoulder tension",
            "dull headache neck stiffness",
            "pressure around forehead temples",
            "head discomfort tight neck muscles",
            "mild headache shoulder tightness",
            "head pressure neck discomfort"
        ],

        "Gastroenteritis": [
            "diarrhea nausea stomach cramps vomiting",
            "loose stools abdominal pain nausea",
            "vomiting diarrhea stomach discomfort",
            "stomach cramps frequent loose motions",
            "nausea abdominal cramps diarrhea",
            "upset stomach vomiting loose stools",
            "abdominal pain frequent diarrhea and fever",
            "fever stomach discomfort vomiting cramps"
        ],

        "Acid Reflux": [
            "heartburn sour taste chest discomfort",
            "burning sensation chest after meals",
            "acid taste mouth throat irritation",
            "stomach acid rising chest burning",
            "heartburn after eating sour burps",
            "upper stomach burning acid taste",
            "throat irritation acid reflux",
            "burning chest discomfort after food"
        ],

        "Dermatitis": [
            "itchy skin redness skin rash",
            "dry skin itching irritation",
            "red patches itchy skin inflammation",
            "skin irritation redness dryness",
            "itchy rash flaky skin",
            "redness itching skin discomfort",
            "dry irritated skin red patches",
            "skin rash itching inflammation"
        ],

        "Urinary Tract Infection": [
            "burning urination frequent urination",
            "pain during urination urinary urgency",
            "frequent urge urinate discomfort",
            "burning sensation passing urine",
            "urinary frequency lower abdominal discomfort",
            "painful urination frequent bathroom visits",
            "urinary urgency burning sensation",
            "frequent urination pelvic discomfort"
        ],

        "Conjunctivitis": [
            "red eyes itching watery discharge",
            "eye redness irritation tearing",
            "itchy eyes sticky discharge",
            "redness eyes eye irritation",
            "watery eyes redness discomfort",
            "eye itching redness discharge",
            "irritated red eyes excessive tearing",
            "eye redness sticky eyelid discharge"
        ],

        "Sinusitis": [
            "facial pressure nasal congestion headache",
            "blocked nose facial pain pressure",
            "sinus pressure headache congestion",
            "facial discomfort runny nose headache",
            "nasal blockage forehead pressure",
            "headache facial tenderness stuffy nose",
            "congestion pressure around cheeks and fever",
            "nasal congestion facial discomfort and fever"
        ],

        "Muscle Strain": [
            "muscle pain tenderness stiffness",
            "pain after physical activity muscle soreness",
            "localized muscle pain swelling",
            "muscle tightness movement discomfort",
            "sore muscles tenderness after exercise",
            "muscle stiffness pain during movement",
            "localized pain muscle tenderness",
            "muscle soreness restricted movement"
        ]
    }

    # Convert dictionary into DataFrame
    rows = []

    for condition, examples in dataset.items():
        for symptoms in examples:
            rows.append({
                "symptoms": symptoms,
                "condition": condition
            })

    df = pd.DataFrame(rows)

    # Create dataset directory
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "symptoms_dataset.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save dataset
    df.to_csv(output_path, index=False)

    # Display dataset information
    print("\n========== DATASET CREATED ==========")

    print(f"Total records: {len(df)}")
    print(f"Total conditions: {df['condition'].nunique()}")
    print(f"Dataset shape: {df.shape}")

    print("\nRecords per condition:")
    print(df["condition"].value_counts())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFever examples by condition:")
    fever_data = df[
        df["symptoms"].str.contains("fever", case=False)
    ]

    print(fever_data[["symptoms", "condition"]].to_string(index=False))

    print("\nDataset saved successfully!")
    print(f"Location: {output_path}")


if __name__ == "__main__":
    create_dataset()
