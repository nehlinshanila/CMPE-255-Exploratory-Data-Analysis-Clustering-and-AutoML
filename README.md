# CMPE 255 — Exploratory Data Analysis Assignment

**Part 1: Tabular and Time-Series Data Analysis**  
**Student:** Shanila Nehlin  
**Course:** CMPE 255 — Data Mining, San José State University

## Overview

This project demonstrates an end-to-end data mining workflow on two public Kaggle datasets. Both notebooks perform exploratory data analysis (EDA), visualization, data cleaning, imputation, feature engineering, clustering, anomaly elimination, feature selection, regression modeling and automated machine learning using AutoViML.

## Video walkthrough

- Part 1 (Airbnb and energy notebooks): **[Replace with your YouTube video URL after uploading]**
- Part 2: To be added when Part 2 is completed.

## Repository structure

```text
README.md
Part-1/
    Airbnb_EDA_AutoML.ipynb
    Energy_TimeSeries_EDA_AutoML.ipynb
    airbnb_model_comparison.csv
    energy_model_comparison.csv
```

The notebooks contain saved execution outputs, charts and final evaluation tables. The CSV files reproduce the saved model comparison tables (to the precision displayed by the notebooks).

## 1. NYC Airbnb — tabular regression

- [Kaggle dataset: New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- [Executed notebook](Part-1/Airbnb_EDA_AutoML.ipynb)
- [Model comparison CSV](Part-1/airbnb_model_comparison.csv)
- Objective: predict nightly listing price in USD using listing characteristics.

### EDA and cleaning

The original data contains 48,895 listings and 16 columns, including numerical measurements, categories, location coordinates, names and review dates. There are 20,141 missing cells: 10,052 each in last review and reviews per month, 21 host names and 16 listing names. No exact duplicate rows were reported. The EDA includes descriptive statistics, missing-value plots, histograms, correlation heatmaps, borough price boxplots, room-type counts and a geographic price scatterplot.

Median nightly prices differ substantially by room type: entire homes/apartments cost $160, private rooms $70 and shared rooms $45. This supports the importance of accommodation type in the prediction task. Prices are right-skewed and include high-priced listings, making RMSE sensitive to large errors.

Listing IDs are deduplicated; nonpositive prices and invalid coordinate/availability values are excluded. Review dates are parsed to create recency and review-presence features. Review rate is set to zero for listings with no reviews. Identifiers, names and the original date are dropped. The cleaned data is split into 39,107 training rows and 9,777 held-out rows using a reproducible random 80/20 split. Numerical median imputation and one-hot encoding are fitted using training data; test columns are aligned to the training categories. Numerical predictors are standardized for clustering and anomaly detection.

### Clustering, anomaly elimination and feature selection

K-means evaluates k=2 through 6 using inertia and silhouette scores on a training sample. The highest silhouette score selects six clusters. PCA provides a two-dimensional visualization. Isolation Forest with 1% contamination flags 392 training observations, which are removed before fitting the main models. The original holdout is not filtered. Cluster labels are included as a feature. Mutual information ranks predictors, retaining 25, including room type, longitude, latitude, host listing count and Manhattan location.

### Evaluation results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Histogram Gradient Boosting | 65.35 | 176.37 | 0.2231 |
| Random Forest | 65.04 | 177.46 | 0.2134 |
| Gradient boosting without anomaly removal | 65.87 | 180.23 | 0.1887 |
| AutoViML | 67.81 | 182.52 | 0.1679 |
| Ridge | 71.98 | 185.97 | 0.1362 |
| Median baseline | 82.73 | 205.10 | -0.0507 |

Histogram Gradient Boosting has the lowest observed holdout RMSE ($176.37) and highest R² (0.2231), while Random Forest has the lowest MAE ($65.04). The relatively modest R² indicates that listing attributes explain only part of the price variation. The comparison with gradient boosting trained without anomaly removal suggests an improvement in RMSE from $180.23 to $176.37 in this run; the feature selection was still based on the filtered training set, so this is not a fully independent ablation of the entire pipeline.

## 2. PJME hourly energy — time-series regression

- [Kaggle dataset: Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- [Executed notebook](Part-1/Energy_TimeSeries_EDA_AutoML.ipynb)
- [Model comparison CSV](Part-1/energy_model_comparison.csv)
- Objective: predict electricity demand (MW) one hour ahead using observed past demand and calendar information.

### EDA and cleaning

The raw dataset has 145,366 observations, two columns (Datetime and PJME_MW) and zero missing cells. There are no exact duplicate rows, but there are four excess duplicate timestamp observations (145,362 distinct timestamps). The mean demand is about 32,080 MW. Visualizations include descriptive statistics, demand distributions, daily average demand, hourly and monthly boxplots and autocorrelation. Time-dependent patterns justify lagged demand and cyclical calendar features.

Timestamps are parsed and sorted. Duplicate timestamps are averaged, nonpositive demand is treated as missing, and the series is reindexed to hourly frequency. Historical inputs are forward-filled causally for up to 24 hours; evaluation targets are never imputed. Lag features use demand 1, 24, 48 and 168 hours earlier. Rolling means over 24 and 168 hours are shifted one hour to avoid using the target hour. Hour, weekday and month are represented using sine/cosine pairs. Rows without required history or observed targets are excluded.

The cleaned data is split chronologically: 116,155 training rows through April 10, 2015 at 22:00 and 29,039 held-out rows beginning at 23:00. Numerical median imputation is fitted on training data only. This evaluation is rolling one-hour-ahead forecasting: actual prior observations are assumed available for each prediction.

### Clustering, anomaly elimination and feature selection

K-means selects two clusters using silhouette scores. The cluster profiles distinguish relatively lower and higher recent demand regimes. Isolation Forest identifies 1,162 training anomalies; the holdout is retained unchanged. Mutual information ranks all 13 predictors, with lag_1 and lag_24 among the most informative. Both median and persistence (previous observed hour) baselines are included.

### Evaluation results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 313.60 | 429.15 | 0.9956 |
| Gradient boosting without anomaly removal | 345.64 | 457.10 | 0.9950 |
| Histogram Gradient Boosting | 349.63 | 466.01 | 0.9948 |
| AutoViML | 395.77 | 527.36 | 0.9934 |
| Ridge | 794.20 | 999.96 | 0.9763 |
| Persistence | 1070.15 | 1373.96 | 0.9552 |
| Median baseline | 5172.61 | 6523.26 | -0.0099 |

Random Forest has the lowest observed MAE (313.60 MW), RMSE (429.15 MW) and highest R² (0.9956). AutoViML also performs strongly (RMSE 527.36 MW; R² 0.9934), beating the persistence baseline (RMSE 1,373.96 MW). These results reflect one-hour-ahead prediction with recent observed demand, not a multi-day forecast or a percentage classification accuracy. In this run, Histogram Gradient Boosting without removing flagged observations outperforms its anomaly-filtered counterpart, illustrating that unusual demand patterns can be useful.

## 3. AutoViML implementation

Both notebooks call the actual AutoViML 0.2.2 library using a reproducible sample of 10,000 eligible training observations and randomized hyperparameter search with an XGBoost model. The full holdout is scored externally in the main notebook. The other trained regressors use all eligible training rows, so their results are not a controlled equal-training-size comparison with AutoViML.

AutoViML runs in a separate Python 3.12 environment provisioned by `uv`, with pinned NumPy, SciPy, pandas, scikit-learn and XGBoost versions. Section 6 includes compatibility fixes for obsolete SciPy/IPython imports and removes the conflicting XGBoost `grow_colmaker` updater setting. These fixes are included in both executed notebooks. AutoViML's internal randomized validation is not appropriate as a standalone estimate of chronological forecast performance; the external energy holdout is used for evaluation.

## 4. How to reproduce / user journey

1. Open [Google Colab](https://colab.research.google.com/) and upload either `.ipynb` file from `Part-1/` (File → Upload notebook).
2. Review the dataset link and objective. Use a fresh CPU runtime if executing the notebook.
3. Run the cells in order, starting with the dataset downloader. The public dataset is fetched using `kagglehub`.
4. Inspect the EDA tables and visualizations, then review the cleaning and feature engineering sections.
5. Inspect the cluster selection plots, PCA projection, Isolation Forest decisions and mutual information plot.
6. Run the manual regression models and compare the baseline and held-out metrics.
7. In Section 6, allow the isolated AutoViML environment to install, apply the compatibility patch and train. Internet access and compatible package wheels are required. No manual package installation or kernel downgrade is intended.
8. Review the final RMSE comparison, actual-versus-predicted plots, residuals and (for energy) the last-week forecast plot. The final cell summarizes key results.
9. The model comparison CSV is written in the notebook runtime. The repository already includes copies extracted from the saved outputs.

The introductory notebook text refers to AutoViML setup in the first cell; in the final executed versions it is actually in Section 6. Saved outputs are provided so the results can be inspected without rerunning training.

## 5. Limitations and conclusions

- Airbnb uses a single random holdout rather than spatial or temporal validation; omitted property details and extreme prices limit performance. Selecting a model by observed holdout performance does not constitute a separate final unbiased test.
- The energy data uses local timestamps; averaging repeated timestamps and regularizing the hourly index introduces daylight-saving-time ambiguity. The chronological holdout uses observed prior demand, and AutoViML's internal tuning does not enforce time order.
- Isolation Forest identifies unusual predictor combinations, not necessarily erroneous data. The energy experiment shows why removing anomalies may not improve forecasting.
- Both notebooks use manual, programmatic EDA; optional automated EDA is not used. The assignment permits manual analysis.
- MAE is the mean absolute error, RMSE emphasizes large errors and R² measures variance explained relative to a mean-based reference. The two datasets have different targets and units, so their absolute errors are not directly comparable.

## References

- Kaggle: [NYC Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- Kaggle: [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- [AutoViML project](https://github.com/AutoViML/Auto_ViML)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
