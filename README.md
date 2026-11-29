# CMPE 255 — Exploratory Data Analysis Assignment

**Part 1: Tabular and Time-Series Data Analysis | Part 2: Agentic EDA**  
**Student:** Shanila Nehlin  
**Course:** CMPE 255 — Data Mining, San José State University

## Overview

Part 2 explores the same Airbnb dataset using a Databricks agent-led EDA workflow, documented below in this README.

This project demonstrates an end-to-end data mining workflow on two public Kaggle datasets. Both Part 1 notebooks perform exploratory data analysis (EDA), visualization, data cleaning, imputation, feature engineering, clustering, anomaly elimination, feature selection, regression modeling and automated machine learning using AutoViML.

## Video walkthrough

- Part 1 (Airbnb and energy notebooks): **[Replace with your YouTube video URL after uploading]**
- Part 2 (Databricks agentic EDA): **[Replace with your Part 2 YouTube video URL after uploading]**

## Repository structure

```text
README.md
Part-1/
    Airbnb_EDA_AutoML.ipynb
    Energy_TimeSeries_EDA_AutoML.ipynb
    airbnb_model_comparison.csv
    energy_model_comparison.csv
Part-2/
    CMPE255_Part2_Agentic_EDA_Airbnb.ipynb
```

The notebooks contain saved execution outputs, charts and final evaluation tables. The CSV files reproduce the saved model comparison tables (to the precision displayed by the notebooks).

## Part 1 — Manual EDA and AutoML

### 1. NYC Airbnb — tabular regression

- [Kaggle dataset: New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- [Executed notebook](Part-1/Airbnb_EDA_AutoML.ipynb)
- [Model comparison CSV](Part-1/airbnb_model_comparison.csv)
- Objective: predict nightly listing price in USD using listing characteristics.

#### EDA and cleaning

The original data contains 48,895 listings and 16 columns, including numerical measurements, categories, location coordinates, names and review dates. There are 20,141 missing cells: 10,052 each in last review and reviews per month, 21 host names and 16 listing names. No exact duplicate rows were reported. The EDA includes descriptive statistics, missing-value plots, histograms, correlation heatmaps, borough price boxplots, room-type counts and a geographic price scatterplot.

Median nightly prices differ substantially by room type: entire homes/apartments cost $160, private rooms $70 and shared rooms $45. This supports the importance of accommodation type in the prediction task. Prices are right-skewed and include high-priced listings, making RMSE sensitive to large errors.

Listing IDs are deduplicated; nonpositive prices and invalid coordinate/availability values are excluded. Review dates are parsed to create recency and review-presence features. Review rate is set to zero for listings with no reviews. Identifiers, names and the original date are dropped. The cleaned data is split into 39,107 training rows and 9,777 held-out rows using a reproducible random 80/20 split. Numerical median imputation and one-hot encoding are fitted using training data; test columns are aligned to the training categories. Numerical predictors are standardized for clustering and anomaly detection.

#### Clustering, anomaly elimination and feature selection

K-means evaluates k=2 through 6 using inertia and silhouette scores on a training sample. The highest silhouette score selects six clusters. PCA provides a two-dimensional visualization. Isolation Forest with 1% contamination flags 392 training observations, which are removed before fitting the main models. The original holdout is not filtered. Cluster labels are included as a feature. Mutual information ranks predictors, retaining 25, including room type, longitude, latitude, host listing count and Manhattan location.

#### Evaluation results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Histogram Gradient Boosting | 65.35 | 176.37 | 0.2231 |
| Random Forest | 65.04 | 177.46 | 0.2134 |
| Gradient boosting without anomaly removal | 65.87 | 180.23 | 0.1887 |
| AutoViML | 67.81 | 182.52 | 0.1679 |
| Ridge | 71.98 | 185.97 | 0.1362 |
| Median baseline | 82.73 | 205.10 | -0.0507 |

Histogram Gradient Boosting has the lowest observed holdout RMSE ($176.37) and highest R² (0.2231), while Random Forest has the lowest MAE ($65.04). The relatively modest R² indicates that listing attributes explain only part of the price variation. The comparison with gradient boosting trained without anomaly removal suggests an improvement in RMSE from $180.23 to $176.37 in this run; the feature selection was still based on the filtered training set, so this is not a fully independent ablation of the entire pipeline.

### 2. PJME hourly energy — time-series regression

- [Kaggle dataset: Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- [Executed notebook](Part-1/Energy_TimeSeries_EDA_AutoML.ipynb)
- [Model comparison CSV](Part-1/energy_model_comparison.csv)
- Objective: predict electricity demand (MW) one hour ahead using observed past demand and calendar information.

#### EDA and cleaning

The raw dataset has 145,366 observations, two columns (Datetime and PJME_MW) and zero missing cells. There are no exact duplicate rows, but there are four excess duplicate timestamp observations (145,362 distinct timestamps). The mean demand is about 32,080 MW. Visualizations include descriptive statistics, demand distributions, daily average demand, hourly and monthly boxplots and autocorrelation. Time-dependent patterns justify lagged demand and cyclical calendar features.

Timestamps are parsed and sorted. Duplicate timestamps are averaged, nonpositive demand is treated as missing, and the series is reindexed to hourly frequency. Historical inputs are forward-filled causally for up to 24 hours; evaluation targets are never imputed. Lag features use demand 1, 24, 48 and 168 hours earlier. Rolling means over 24 and 168 hours are shifted one hour to avoid using the target hour. Hour, weekday and month are represented using sine/cosine pairs. Rows without required history or observed targets are excluded.

The cleaned data is split chronologically: 116,155 training rows through April 10, 2015 at 22:00 and 29,039 held-out rows beginning at 23:00. Numerical median imputation is fitted on training data only. This evaluation is rolling one-hour-ahead forecasting: actual prior observations are assumed available for each prediction.

#### Clustering, anomaly elimination and feature selection

K-means selects two clusters using silhouette scores. The cluster profiles distinguish relatively lower and higher recent demand regimes. Isolation Forest identifies 1,162 training anomalies; the holdout is retained unchanged. Mutual information ranks all 13 predictors, with lag_1 and lag_24 among the most informative. Both median and persistence (previous observed hour) baselines are included.

#### Evaluation results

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

### 3. AutoViML implementation

Both notebooks call the actual AutoViML 0.2.2 library using a reproducible sample of 10,000 eligible training observations and randomized hyperparameter search with an XGBoost model. The full holdout is scored externally in the main notebook. The other trained regressors use all eligible training rows, so their results are not a controlled equal-training-size comparison with AutoViML.

AutoViML runs in a separate Python 3.12 environment provisioned by `uv`, with pinned NumPy, SciPy, pandas, scikit-learn and XGBoost versions. Section 6 includes compatibility fixes for obsolete SciPy/IPython imports and removes the conflicting XGBoost `grow_colmaker` updater setting. These fixes are included in both executed notebooks. AutoViML's internal randomized validation is not appropriate as a standalone estimate of chronological forecast performance; the external energy holdout is used for evaluation.

### 4. How to reproduce / user journey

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

### 5. Limitations and conclusions

- Airbnb uses a single random holdout rather than spatial or temporal validation; omitted property details and extreme prices limit performance. Selecting a model by observed holdout performance does not constitute a separate final unbiased test.
- The energy data uses local timestamps; averaging repeated timestamps and regularizing the hourly index introduces daylight-saving-time ambiguity. The chronological holdout uses observed prior demand, and AutoViML's internal tuning does not enforce time order.
- Isolation Forest identifies unusual predictor combinations, not necessarily erroneous data. The energy experiment shows why removing anomalies may not improve forecasting.
- Both notebooks use manual, programmatic EDA; optional automated EDA is not used. The assignment permits manual analysis.
- MAE is the mean absolute error, RMSE emphasizes large errors and R² measures variance explained relative to a mean-based reference. The two datasets have different targets and units, so their absolute errors are not directly comparable.

## Part 2 — Agentic Exploratory Data Analysis with Databricks

### Objective

Use Databricks notebook Agent Mode (as introduced in the course slide deck) to perform exploratory data analysis with natural-language instructions rather than hand-writing the analysis. The dataset is the NYC Airbnb Open Data 2019 dataset, also used in Part 1. The exported notebook documents the resulting Python analysis and its saved outputs.

- [Executed notebook](Part-2/CMPE255_Part2_Agentic_EDA_Airbnb.ipynb)
- [Dataset on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)

### User journey and reproduction

1. Open a Databricks workspace and upload `AB_NYC_2019.csv` as a table. The exported notebook reads `workspace.default.airbnb_2019` via `spark.table`. Use your own catalog/schema name if different. Enable Python serverless compute or an appropriate Spark compute resource.
2. Create a Python notebook and open the Databricks AI assistant / Agent Mode. Ask it to plan an EDA, generate and execute cells, check results, correct errors and explain findings. An example prompt is included below; the exact interaction history is not stored in the exported notebook.
3. Review the proposed plan and let the agent inspect the table, run the data-quality audit and produce visualizations. Verify actual outputs rather than relying on a prose answer alone.
4. Review the cleaning choices, including validation of categorical values and coordinates. The notebook converts Spark data to pandas and cleans a copy without writing changes to the source table.
5. Review feature engineering, the clustering model and Isolation Forest anomaly flags. Inspect the elbow/silhouette plots, cluster profiles and anomaly comparisons.
6. Export the notebook as IPython (`.ipynb`) with outputs included. The supplied export has 17 code cells, saved outputs and eight PNG figures, with no saved execution errors. A different CSV import may produce different results; the reported counts refer to the actual exported table.
7. In the video, show the agent interface, prompt/plan or available history, generated code, outputs, and the exported artifact. The notebook export does not independently establish who authored each cell; capture genuine agent interaction as evidence if available.

#### Example agent prompt

> Act as an autonomous data science agent. Locate the Airbnb 2019 table in Unity Catalog, plan and execute a comprehensive EDA, inspect schema, missing values, duplicates, invalid values and outliers, create visualizations, clean and impute a copy without changing the source table, engineer features, perform K-Means and Isolation Forest, explain the rationale and findings, debug errors, and summarize the computed results and limitations. Preserve the code and outputs in the notebook. Do not fabricate results.

This is a suggested reproduction prompt, not a transcript of the original interaction.

### Executed results

| Metric | Observed result |
|---|---:|
| Imported rows | 49,079 |
| Original columns | 16 |
| Distinct hosts (before validation) | 37,361 |
| Missing last review | 10,373 (21.14%) |
| Missing reviews per month | 10,216 (20.82%) |
| Fully duplicated rows (before validation) | 15 |
| Structurally invalid rows removed | 344 |
| Repeated IDs removed after structural filtering | 8 |
| Zero prices imputed | 11 |
| Minimum-night values capped in derived feature | 14 |
| Cleaned rows | 48,727 |
| Residual null cells after cleaning | 1 |
| K-Means selected k | 3 |
| Sampled silhouette score | 0.2290 |
| Isolation Forest flags | 975 (2.0%) |

#### EDA findings

The imported table contains unusual category values and coordinates consistent with field shifts. Raw cardinalities (71 borough labels and 80 room-type labels) are implausible for the expected five boroughs and three room types. The agent's analysis applies a structural mask before plotting. Among the 48,735 structurally valid rows:

- Mean nightly price is $152.70; median is $106.00. Skew is 19.13 and maximum is $10,000, indicating a heavy right tail. The 95th percentile is $355 and the 99th percentile is $799.
- Entire homes/apartments (25,348) have a median nightly price of $160; private rooms (22,229) $70; shared rooms (1,158) $45.
- Manhattan has 21,598 listings, Brooklyn 20,057, Queens 5,630, Bronx 1,080 and Staten Island 370.
- Manhattan has the highest median nightly price for entire homes/apartments ($191), compared with Brooklyn ($145) and Queens ($120).
- 17,512 listings (35.9%) show zero available days, while 8,070 (16.6%) show more than 300 available days.
- Shared rooms have a mean availability of 161.9 days, compared with 111.8 for entire homes and 110.9 for private rooms.
- Number of reviews and reviews per month have Pearson correlation 0.55; price has weak linear associations with the listed numerical features (longitude −0.15).

#### Cleaning and feature engineering

Validate room and borough categories, price and NYC coordinate ranges; remove structurally invalid rows and repeated IDs; fill review rates with zero after confirming that missing review rates in structurally valid rows correspond to zero reviews. Use a review-missing indicator and latest review date as a placeholder. Fill residual numeric and text fields as documented in the code. Replace zero prices with borough-by-room-type median positive prices. Preserve original minimum nights while adding a capped feature. Create log price, review recency, availability ratio, occupancy and revenue proxies, and host/stay categories.

#### Clustering and anomalies

Log-transform skewed inputs and standardize eight features. Sweep k=2–8 using inertia and silhouette (10,000-row silhouette sample); k=3 gives the highest score (0.2290). Cluster sizes are 15,989, 4,686 and 28,052. Cluster 1 is 68.5% Manhattan. The modest silhouette indicates overlapping groups, not sharply separated market segments.

Isolation Forest uses 200 trees and 2% contamination. It flags 975 listings, not deletes them. Flagged listings have median availability 302 days versus 44 overall, median host portfolio 43 versus 1, and median price $137 versus $106. These are unusual combinations, not proof of errors or fraud.

### Comparison with Part 1

| Aspect | Part 1: manual Colab | Part 2: Databricks agent workflow |
|---|---|---|
| Input rows | 48,895 Airbnb CSV records | 49,079 imported table rows |
| Workflow | Manually specified Python pipeline | Natural-language agent-led EDA workflow; exported code and outputs are inspectable |
| Clustering | 6 clusters, training-only predictors | 3 clusters, full cleaned descriptive dataset including price |
| Anomalies | 392 training anomalies removed (1% setting) | 975 listings flagged (2% setting), retained |
| Modeling | Held-out regression and AutoViML | Descriptive EDA and unsupervised methods |

The two imports, feature sets, sample scopes and contamination settings differ. Cluster counts and anomaly counts are therefore not a controlled performance comparison. The imported table shows structural corruption, but the exact reason for its different row count cannot be established from the export alone.

### Limitations and conclusion

The data is a historical 2019 snapshot, not current prices. Unavailable days may be blocked by hosts rather than booked; estimated annual revenue and occupancy are proxies, not measured revenue or occupancy. Imputing zero prices and capping minimum nights are analytical choices rather than verified corrections. One residual missing cell remains after cleaning; the clustering matrix excludes missing features. Price is used to describe market segments, not to predict itself. No supervised model or AutoViML is claimed for Part 2 because the stated requirement is agentic EDA. The exported notebook ends with anomaly detection; this README provides the consolidated findings and limitations separately. Genuine agent conversation screenshots or a screen recording are valuable evidence of the agent-driven workflow.

## References
- Kaggle: [NYC Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- Kaggle: [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- [AutoViML project](https://github.com/AutoViML/Auto_ViML)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Databricks Free Edition](https://www.databricks.com/learn/free-edition)
