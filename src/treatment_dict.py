"""
Maps PlantVillage-style class names to human-readable disease names and
treatment / prevention advice shown in the Streamlit UI.

Keys use the common PlantVillage naming convention: "<Crop>___<Condition>".
If your class_names.json uses different labels, the lookup falls back to a
generic message so the app never crashes on an unseen class.
"""

TREATMENT_DB = {
    "Tomato___Early_blight": {
        "display_name": "Tomato Early Blight",
        "treatment": ["Apply Mancozeb or Chlorothalonil fungicide", "Remove and destroy infected leaves"],
        "prevention": ["Avoid overhead watering", "Rotate crops yearly", "Ensure good air circulation between plants"],
    },
    "Tomato___Late_blight": {
        "display_name": "Tomato Late Blight",
        "treatment": ["Apply copper-based fungicide", "Remove infected plants immediately to stop spread"],
        "prevention": ["Avoid overhead irrigation", "Plant resistant varieties", "Improve field drainage"],
    },
    "Tomato___Bacterial_spot": {
        "display_name": "Tomato Bacterial Spot",
        "treatment": ["Apply copper-based bactericide", "Remove severely infected foliage"],
        "prevention": ["Use disease-free seeds", "Avoid working in fields when leaves are wet"],
    },
    "Tomato___Leaf_Mold": {
        "display_name": "Tomato Leaf Mold",
        "treatment": ["Apply appropriate fungicide (e.g. chlorothalonil)", "Increase greenhouse/field ventilation"],
        "prevention": ["Reduce humidity around plants", "Space plants for airflow"],
    },
    "Tomato___healthy": {
        "display_name": "Healthy Tomato Leaf",
        "treatment": ["No treatment needed"],
        "prevention": ["Continue regular monitoring", "Maintain balanced fertilization and watering"],
    },
    "Potato___Early_blight": {
        "display_name": "Potato Early Blight",
        "treatment": ["Apply Mancozeb or Azoxystrobin fungicide", "Remove infected foliage"],
        "prevention": ["Rotate crops with non-solanaceous plants", "Avoid excess nitrogen fertilizer"],
    },
    "Potato___Late_blight": {
        "display_name": "Potato Late Blight",
        "treatment": ["Apply copper-based or systemic fungicide immediately", "Destroy infected plants to prevent spread"],
        "prevention": ["Use certified disease-free seed potatoes", "Avoid dense planting"],
    },
    "Potato___healthy": {
        "display_name": "Healthy Potato Leaf",
        "treatment": ["No treatment needed"],
        "prevention": ["Continue regular monitoring", "Maintain proper irrigation schedule"],
    },
    "Corn_(maize)___Common_rust_": {
        "display_name": "Corn Common Rust",
        "treatment": ["Apply foliar fungicide if severe", "Remove heavily infected leaves"],
        "prevention": ["Plant rust-resistant hybrids", "Avoid late planting"],
    },
    "Corn_(maize)___healthy": {
        "display_name": "Healthy Corn Leaf",
        "treatment": ["No treatment needed"],
        "prevention": ["Continue regular field monitoring"],
    },
    "Pepper,_bell___Bacterial_spot": {
        "display_name": "Bell Pepper Bacterial Spot",
        "treatment": ["Apply copper-based bactericide", "Remove infected plant debris"],
        "prevention": ["Use certified disease-free seeds", "Avoid overhead irrigation"],
    },
    "Pepper,_bell___healthy": {
        "display_name": "Healthy Bell Pepper Leaf",
        "treatment": ["No treatment needed"],
        "prevention": ["Continue regular monitoring"],
    },
    "Grape___Black_rot": {
        "display_name": "Grape Black Rot",
        "treatment": ["Apply fungicide during early growing season", "Remove mummified fruit and infected leaves"],
        "prevention": ["Prune for good air circulation", "Clean up fallen leaves each season"],
    },
    "Apple___Apple_scab": {
        "display_name": "Apple Scab",
        "treatment": ["Apply fungicide at bud break", "Remove and destroy fallen leaves"],
        "prevention": ["Plant resistant varieties", "Ensure good canopy airflow"],
    },
}

_GENERIC_FALLBACK = {
    "treatment": ["Consult a local agricultural extension officer for a targeted treatment plan"],
    "prevention": ["Practice crop rotation", "Monitor fields regularly for early symptoms",
                   "Maintain balanced soil nutrition and proper irrigation"],
}


def get_treatment_info(class_name):
    """Returns a dict with display_name, treatment (list), prevention (list)."""
    if class_name in TREATMENT_DB:
        return TREATMENT_DB[class_name]

    info = dict(_GENERIC_FALLBACK)
    info["display_name"] = class_name.replace("___", " - ").replace("_", " ")
    return info
