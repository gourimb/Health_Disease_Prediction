from django.shortcuts import render

# Create your views here.
from django.shortcuts import render
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

# Import EDA function
from . import eda   # your eda.py file

#Home Page
def home(request):
    return render(request, 'Healthapp/home.html')


# -----------------------
# --- EDA VIEW ---------
# -----------------------
# views.py

# --- EDA Page ---
from .eda import generate_eda   # ✅ import helper

def eda_view(request):
    context = generate_eda()   # get plots + stats
    return render(request, "Healthapp/eda.html", context)




# -----------------------
# --- LOAD MODELS -------
# -----------------------
BASE_DIR = Path(__file__).resolve().parent

# Load features list and encoder
features = joblib.load(BASE_DIR / "models" / "HD_features.pkl")
encoder = joblib.load(BASE_DIR / "models" / "disease_label_encoder.pkl")

# Load all models (dictionary)
models = joblib.load(BASE_DIR / "models" / "all_models_HD.joblib")

# Load best model
best_model = joblib.load(BASE_DIR / "models" / "best_model_HD.pkl")


# ✅ Load top symptoms from EDA
try:
    top_symptoms = joblib.load(BASE_DIR / "models" / "top_symptoms.pkl")
except:
    top_symptoms = features  # fallback if file not found


# -----------------------
# --- PREDICT VIEW ------
# -----------------------
def predict(request):
    if request.method == "POST":
        # Default user input vector (all symptoms = 0)
        user_input = np.zeros(len(features))

        # Read model choice
        model_choice = request.POST.get("model_choice", "best_model")
        if model_choice == "best_model":
            model = best_model
        else:
            model = models.get(model_choice, best_model)

        # Fill in values for selected symptoms
        for symptom in top_symptoms:
            if symptom in features:  # make sure it's valid
                val = request.POST.get(symptom, "0")
                user_input[features.index(symptom)] = int(val)

        # Convert to DataFrame
        input_df = pd.DataFrame([user_input], columns=features)

        # Prediction
        prediction = model.predict(input_df)[0]
        disease = encoder.inverse_transform([prediction])[0]

        return render(
            request,
            "Healthapp/result.html",
            {"prediction": disease, "model_used": model_choice},
        )

    # If GET request → show form
    return render(
        request,
        "Healthapp/prediction.html",
        {
            "symptoms": top_symptoms,
            "model_choices": ["best_model"] + list(models.keys()),
        },
    )