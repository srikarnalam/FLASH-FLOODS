# # 🌊 FlashGuard

**AI-Based Flash Flood Prediction & Early Warning Prototype**

FlashGuard is a student AI/ML prototype that converts environmental inputs into an understandable flash-flood risk category: **Low, Moderate, High, or Critical**.

## What the prototype demonstrates

- Environmental feature-based prediction
- Random Forest classification
- Interactive Streamlit dashboard
- Risk probabilities and visualizations
- Recent prediction history during a session
- Responsible-use messaging
- IBM Bob as a development-time AI partner for planning, coding assistance, testing, code review and documentation

## Important limitation

The bundled dataset is **synthetic/demo data** for educational purposes. The model's performance on this dataset must not be presented as real-world flood-prediction accuracy. Real deployment would require validated historical observations, hydrological/geospatial variables, calibration, uncertainty analysis, rigorous testing and expert review.

FlashGuard is not an official emergency-warning system. Follow official disaster-management and weather authorities during real flood conditions.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Project structure

```text
FlashGuard/
├── app/app.py
├── data/flash_flood_demo_dataset.csv
├── models/flashguard_rf.pkl
├── src/preprocessing.py
├── src/predict.py
├── src/train_model.py
├── tests/test_prediction.py
├── bob/                    # IBM Bob workflow artifacts/templates
├── IBM_BOB_WORKFLOW.md
├── AGENTS.md
└── requirements.txt
```

## IBM Bob workflow

IBM Bob is **not embedded as the runtime ML model**. It is used during development as an AI software-development partner. The intended workflow is:

**Bob → Plan → Build → Test → Review → Document → FlashGuard**

Use `bob/IBM_BOB_PROMPTS.md` for the exact prompts. Only claim Bob was used after actually running the prompts and reviewing the resulting changes. Keep screenshots/evidence from the real Bob sessions for the internship submission.

## Suggested demo flow

1. Open Prediction.
2. Enter environmental conditions.
3. Click **Analyze Flood Risk**.
4. Show the predicted category and probability chart.
5. Open Dashboard and show demo-data visualizations.
6. Open IBM Bob Workflow and explain how Bob supported development.
7. Open About Project and explain limitations/future scope.

## Future scope

- Real-time weather/rainfall APIs
- Location-aware prediction
- GIS flood-risk maps
- IoT water-level sensors
- Mobile notifications
- Validated historical datasets
- Expert-reviewed thresholds and uncertainty analysis
