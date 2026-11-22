"""
Recommendation engine for the AI-Based Smart Trip Planner.

Modules (each has one job):
    paths             - project-root based file locations (no absolute paths)
    data_loader       - read the cleaned CSV files and the notebook's train/test split
    text_processing   - text preprocessing for TF-IDF
    catalog           - one attraction table covering Indonesia (Kaggle) and Pakistan (activities.json)
    collaborative     - matrix-factorisation rating model (recovered Surprise SVD + NumPy trainer)
    content_based     - TF-IDF + cosine similarity
    hybrid            - combines both, handles cold start, filters
    evaluation        - RMSE/MAE, Precision/Recall/F1@K
    itinerary         - time-, budget- and weather-aware day-by-day planner
    service           - ties everything to the existing weather/currency/expense code
"""
