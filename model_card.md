# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model was created as a Random Forest Classifier to classify whether or not an individual will have an income over $50k based on demographics features.  The model was trained on 1994 census data, which was extracted by Barry Becker and publiced by UCI.  It uses 100 trees, a max depth of 15 and a random state of 42 for repeatability.  It was built with scikit-learn 1.5.1 on Python 3.10.22.

## Intended Use

The data and the model is intended for academic use for training, testing and deploying a model, and not as a production model.  The model is used to predict if a person makes more than $50k per year based on demographics attributes from census data with a label for "salary".

## Training Data

The model was trained on the extracted census data from UCI, which has 32,561 rows, 14 features and the salary label.  80% of the data was used for training, stratified by "salary" to ensure both splits had the same balance.

## Evaluation Data

The remaining 20% of data was used for evaluation of the model.  Slightly over 24% of the individuals in that data ear over $50k per year.

## Metrics

The model was evaluated with precision, recall and F1 score to measure it's effectiveness in predicting whether an individual's annual income exceeds $50k.

- Precision (0.7932) is the proportion of individuals predicted to earn over $50k annually who actually do earn over $50k.
- Recall (0.5918) is the proportion of individuals who actually earn over $50k that the model correctly identified.
- F1 Score (0.6779) is the harmonic mean of precision and recall, which balances the two in a single score.

The model is usually right when it predicts that someone earns over $50k, but it misses about 41% of the people who actually do.

The table below breaks down performance by some demographics from the slice_output.txt, the full results can be found there.

| Slice | Count | Precision | Recall | F1 |
|---|---|---|---|---|
| education: Bachelors | 1,096 | 0.7425 | 0.8513 | 0.7932
| education: HS-grad | 2,120 | 0.8660 | 0.2478 | 0.3853
| race: Black | 662 | 0.8000 | 0.5161 | 0.6275
| race: White | 5,533 | 0.7983 | 0.5950 | 0.6818
| sex: Female | 2,158 | 0.8571 | 0.5388 | 0.6617
| sex: Male | 4,355 | 0.7835 | 0.6017 | 0.6806

## Ethical Considerations

The data contains demographics about race and gender and associated income levels, which are used as inputs.  The model could use this data to skew future predicitions based on historical inequalities.  The model finds about 60% of the high earners among men, but only 54% amount women.

## Caveats and Recommendations

The data is quite old, a lot of things have changed since 1994.  Entire industries, such as AI and social media, have been created or transformed, which has changed income dynamics drastically.

Additionally, the buying power of $50k has dropped considerably with inflation and the increase in salaries since then.

Futere work should include tuning the hyperparameters and testing different models to increase the recall score.  Training and testing the model on more recent data would probably produce completely different results, which would be interesting to compare.