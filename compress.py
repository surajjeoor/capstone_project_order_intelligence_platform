import joblib
model=joblib.load("models/eta_bundle.joblib")
joblib.dump(model, "models/eta_pipeline.joblib", compress=3)