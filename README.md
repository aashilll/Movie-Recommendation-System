# Hybrid Movie Recommendation System

A modern movie recommendation system that combines content-based and collaborative filtering approaches to suggest movies based on two factors (1) user preferences and (2) movie similarities.

## Click this link to try the project out: https://movie-recommendation-system-aashil.streamlit.app/

## Features

- **Hybrid Recommendations**: Combines genre-based content filtering with user collaborative filtering
- **Interactive Web App**: Built with Streamlit for easy movie discovery
- **Two Recommendation Modes**:
  - By Movie: Get recommendations similar to a selected movie
  - By User ID: Get personalized recommendations for a specific user
- **Real Dataset**: Uses the MovieLens 100k dataset with 100,000+ ratings

## Tech used

- **Python** - Core language
- **Streamlit** - Web app framework
- **Implicit** - Collaborative filtering library
- **Scikit-learn** - Machine learning utilities
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing

## System Requirements

- **Python**: 3.8 or higher (tested on Python 3.13.9)
- **RAM**: At least 2GB free memory
- **Storage**: ~500MB for dependencies and models

## Installation (In case you want to run it locally)

### Option 1: Virtual Environment (Recommended)

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd movie-recommendation-project
   ```

2. **Create a virtual environment:**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Option 2: Direct Installation

If you prefer not to use a virtual environment:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Run the Jupyter notebook to train the recommendation models:
```bash
jupyter notebook notebooks/recommender_build.ipynb
```

This will:
- Load and preprocess the MovieLens dataset
- Train content-based similarity model
- Train collaborative filtering model using ALS
- Save trained models to `models/` directory

### Running the Web App

Start the Streamlit application:
```bash
streamlit run app/app.py
```

The app will be available at `http://localhost:8501`

## Project Structure

```
movie-recommendation-project/
├── app/
│   └── app.py                 # Streamlit web application
├── data/
│   ├── u.data                 # MovieLens ratings data
│   └── u.item                 # MovieLens movie data
├── models/                    # Trained models (generated)
│   ├── als_model.pkl
│   ├── cosine_sim.npy
│   ├── movies.csv
│   └── user_item.npz
├── notebooks/
│   └── recommender_build.ipynb # Model training notebook
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## How It Works

### Content-Based Filtering
- Analyzes movie genres using TF-IDF vectorization
- Computes cosine similarity between movies
- Recommends movies with similar genre profiles

### Collaborative Filtering
- Uses Alternating Least Squares (ALS) matrix factorization
- Learns latent factors for users and movies
- Predicts ratings based on user-item interactions

### Hybrid Approach
- Content-based recommendations provide initial candidates
- Collaborative filtering re-ranks based on predicted user preferences
- Combines the best of both worlds for accurate recommendations


## Acknowledgments
- MovieLens dataset by GroupLens Research
- Inspired by modern recommendation systems like Netflix and Amazon
- Project Built by Aashil Hussain
