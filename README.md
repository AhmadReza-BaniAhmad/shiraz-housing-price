# Shiraz Housing Price Prediction

Predicting residential sale prices in Shiraz, Iran, from Divar listings using
machine learning and deep learning.

Bachelor's project — *Design and implementation of a house price prediction model for Shiraz based on online listing data (Divar)*.

## Project Overview

Housing prices depend on many factors such as neighborhood, area, construction
year and amenities, which makes them hard to estimate for buyers and sellers.
This project collects real sale listings from [Divar](https://divar.ir),
cleans them, explores the data, and trains and compares several models that
predict the **price per square meter**. Apartments and houses/villas are
modeled separately because their features differ.

## Dataset

- Source: for-sale listings of apartments and houses/villas in Shiraz, collected from Divar (Mehr 1405 / autumn 2026) with the separate [divar-house-scraper](https://github.com/mobin-torabi/divar-house-scraper) tool.
- Raw data: **9,668 listings** (5,014 apartments, 4,654 houses/villas), 48 columns.
- After cleaning: **4,915 apartments** (14 columns) and **4,558 houses/villas** (12 columns), about 98% of the raw data.
- The raw scraped file is **not published** in this repository (see [Data and Privacy](#data-and-privacy)). The cleaned datasets are in `data/processed/`.
- Target: `log(1 + price per m²)`; predictions are converted back to million toman per m².

| Group | Predictors |
|---|---|
| Apartment (12) | Neighborhood, Area, Year built, Rooms, Floor no, Units per floor, Elevator, Parking, Storage, Balcony, Orientation, Deed type |
| House/Villa (10) | Neighborhood, Area, Land area, Year built, Rooms, Parking, Storage, Balcony, Deed type, Building floors |

## Project Goals

- Collect and inspect listing data
- Clean and preprocess the dataset
- Perform exploratory data analysis (EDA)
- Train and compare machine learning and deep learning models
- Evaluate models using MAE, RMSE, MAPE and R²

## Technologies

- Python
- Pandas, NumPy
- Scikit-learn (Linear Regression, Random Forest, Gradient Boosting)
- TensorFlow / Keras (neural network)
- Matplotlib, Seaborn
- Requests (data collection), Jupyter Notebook
- Git and GitHub

## Repository Structure

```
shiraz-housing-price/
├── data/
│   ├── raw/            # shiraz_listings.xlsx (NOT included; create it with the scraper)
│   └── processed/      # apartment_clean.csv, villa_clean.csv
├── images/             # figures used in the reports
├── reports/
│   ├── thesis.pdf               # bachelor's project report (Persian)
│   ├── article.pdf              # article (Persian)
│   ├── extended_abstract.pdf    # extended abstract (Persian)
│   └── defense_slides.pdf       # defense presentation (Persian)
├── notebooks/
│   ├── data_audit.ipynb     # cleaning and exploratory analysis
│   └── modeling.ipynb       # training, evaluation, saved models
├── src/
│   └── inspect_data.ipynb   # first look at the raw data
├── requirements.txt
└── README.md
```

## Installation and Usage

1. Clone the repository and install the dependencies (Python 3.9+ recommended):

   ```bash
   git clone https://github.com/AhmadReza-BaniAhmad/shiraz-housing-price.git
   cd shiraz-housing-price
   python -m venv .venv
   # Windows: .venv\Scripts\activate    |  Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Choose how to run the project:

   **Quick start — modeling only.** The cleaned datasets are included in `data/processed/`, so you can run `notebooks/modeling.ipynb` directly. It trains the five models for each property type, evaluates them and saves them to `saved_models/`.

   **Full pipeline — from raw data.** The raw data are not included. Collect them with the separate [divar-house-scraper](https://github.com/mobin-torabi/divar-house-scraper) (it is not part of this repository; follow its README) and put the resulting `.xlsx` file in `data/raw/` as `shiraz_listings.xlsx`. New listings will change the results reported here. Then run the notebooks in this order:

   1. `src/inspect_data.ipynb` — inspect the raw data
   2. `notebooks/data_audit.ipynb` — clean the data and write `data/processed/*.csv`, plus EDA figures
   3. `notebooks/modeling.ipynb` — train, evaluate and save the models

3. Start Jupyter:

   ```bash
   jupyter notebook
   ```

The saved models (`*.pkl`, `*.keras`, `hybrid_weights.json`) and the preprocessing pipelines can be reloaded to predict the price of a new property; see the last section of `modeling.ipynb`.

## Models

For each property type (apartment, house/villa) five models are trained on the same 80/20 train/test split (seed 42):

| Model | Notes |
|---|---|
| Linear Regression | baseline |
| Random Forest | 100 trees (apartment), 50 trees (villa) |
| Gradient Boosting | 500 trees, learning rate 0.1, depth 3 |
| Neural Network | 64–32–1, ReLU, Adam (lr 0.001), early stopping |
| Hybrid | 0.2 × Neural Network + 0.8 × Gradient Boosting (log space) |

Preprocessing: median imputation for numeric features, standard scaling, one-hot encoding for categorical features.

## Results

Test-set results (MAE and RMSE in million toman per m², MAPE in %):

**Apartments**

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Linear Regression | 22.28 | 34.85 | 13.92 | 0.8082 |
| Random Forest | **21.59** | 34.19 | **13.60** | 0.8154 |
| Neural Network | 27.96 | 41.83 | 18.17 | 0.7236 |
| Gradient Boosting | 22.74 | **33.83** | 14.21 | **0.8193** |
| Hybrid | 22.48 | 33.86 | 13.94 | 0.8189 |

**Houses / Villas**

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Linear Regression | **35.92** | **76.10** | 45.65 | **0.6575** |
| Random Forest | 41.02 | 83.53 | 50.94 | 0.5873 |
| Neural Network | 43.55 | 84.63 | 47.52 | 0.5764 |
| Gradient Boosting | 37.63 | 78.53 | 46.54 | 0.6353 |
| Hybrid | 36.39 | 77.47 | **43.31** | 0.6450 |

![Model comparison](images/model_cmp.png)

### Analysis

- **Apartments:** Gradient Boosting has the best R² (0.8193); the Hybrid model (0.8189) and Random Forest (0.8154) are very close. The neural network is the weakest model (0.7236).
- **Houses/Villas:** Linear Regression has the best R² (0.6575), while the Hybrid model has the lowest MAPE (43.31%). Accuracy is lower than for apartments because villa prices are far more dispersed (price per m² from 2.68 to 1,666.67 million toman).
- **Feature importance (permutation importance):** the *neighborhood* is the most important feature, followed by *area* and *year built*; elevator (apartments) and land area (villas) come next. Neighborhood ranks first in all five apartment models and in four of the five villa models (in the villa Random Forest, area ranks first).

![Feature importance](images/importance.png)

| Exploratory analysis | |
|---|---|
| ![Price distribution](images/price_dist.png) | ![Log price distribution](images/log_dist.png) |
| ![Price vs area](images/scatter_area.png) | ![Neighborhoods](images/neighborhoods.png) |

### Limitations

Listing prices are asking prices, not final transaction prices, and the data cover a single time period. Adding geographic coordinates, collecting data over several periods and tuning hyperparameters could improve the results.

## Data and Privacy

- The data are publicly visible sale listings from Divar, collected only for educational and research purposes. No contact information (phone numbers, seller names) is collected by the scraper.
- Text and identifier columns (title, description, listing URL, token) are removed during cleaning. The published files in `data/processed/` contain only property attributes and prices.
- The raw scraped file is not published. Divar and its users own their listing content; if you collect data yourself, check Divar's terms of use first.


## Researcher

- **Name:** Ahmadreza Bani Ahmad
- **Supervisor:** Ms. Fatemeh Jokar
- **University:** National University of Skills, Shiraz (Shahid Bahonar)
- **GitHub:** [AhmadReza-BaniAhmad](https://github.com/AhmadReza-BaniAhmad)
- **Contact:** ** ahmadreza.baniahmad@gmail.com **

## Acknowledgements

Data collection uses the open-source [divar-house-scraper](https://github.com/mobin-torabi/divar-house-scraper) by mobin-torabi. All listing data belong to Divar and are used here for educational purposes only.