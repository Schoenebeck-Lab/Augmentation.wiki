# 2 Steps optimization
This page provides a detailed guide on replicating our results and using the AIxChem pipeline for the 2-step optimization scenario. In this example, we will use the **S<sub>N</sub>Ar dataset** (`buttar_norrby_dataset.csv`), applying the **Random Forest algorithm** with **Additive Gaussian Noise (AGN)**. 

> [!NOTE]
> Before starting it can be useful to perform some Explanatory Data Analysis using the `visual_exploration.ipynb` notebook.

> [!NOTE]
> Another example is provided for the **S<sub>N</sub>Ar extended dataset** (`leitch_dataset.csv`), this dataset is smaller (74 reactions x 3 descriptors) and will run faster.

***
# 1. 1<sup>st</sup> Step: Optimization of Random Forest hyperparameters
The first step consists of optimizing RF hyperparameters through a grid search. The Python script to execute this step is `opt_RF.py`. Before running it, a few preparatory steps are required:

1. `DATA`, specify the path to the .csv file where the dataset is stored.
2. `LABELS`, define the target variable (label). In the **S<sub>N</sub>Ar dataset** is "_exp_activation_energy_".
3. `RESULTS`, set the path where the optimization results will be saved.

Once these parameters are configured, you need to define the N_AUG parameter. This parameter allows you to simulate different levels of data availability. You can split the training set into various training sizes by providing a list of floats (e.g., 0.05 corresponds to using 5% of the training set).

```ruby
N_AUG = [
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0
]
```

> [!CAUTION]
> Be careful when defining these splits. The training set consists of 75% of the original dataset. **Using 5% of the training dataset means training a model with approximately 16 data points (0.05 X 0.75 X 443)**. Some model implementations may have a minimum data requirement. 

## 1.1 Data Cleaning and Cross-Validation

After specifying the N_AUG parameters, the next step involves performing data cleaning operations: 

* **Shuffling** the dataset to ensure randomness.
* **Removing rows with NaN values** to prevent issues during model training.
* **Dropping non-informative column**s that are irrelevant for prediction (e.g., "_Unnamed: 0_" in the S<sub>N</sub>Ar dataset).
* **Applying a Pearson Correlation test** to eliminate highly correlated descriptors (threshold = 0.8).
* **Performing cross-validation** using a **4-fold cross-validation repeated 5 times**, as explained in the main text.

Here is how this is implemented in the code:
```ruby
# Load the data & clean it
dataset = Dataset(DATA, target=LABELS, sep=",").dropna(axis=0).shuffle(random_state=42)

# Drop the index column
dataset.X.drop(columns=["Unnamed: 0"], inplace=True)

# Drop highly correlated descriptors
dataset.correlation(thr=0.8)

# Define cross-validation strategy
cv = CrossValidator(splitter=RepeatedKFold(n_splits=4, n_repeats=5, random_state=42))
```

## 1.2 Scaling the data

Before proceeding, we apply standard scaling to all features:

```ruby
# Standard Scaling of all columns
preprocess.Scaler()
```
## 1.3 Defining Grid Search

Next, we define the grid search for Random Forest hyperparameter optimization. For practicality, we limit the grid to 15 models:

```ruby
"RF": GridOptimizer(
        regression.RandomForest, params={
             'n_estimators': [100, 200, 500, 1000, 2000],
              'max_depth': [None, 10, 20],
              'min_samples_split': [2],
              'min_samples_leaf': [1],
              'random_state': [42]})
```

> [!WARNING]
> We use a reduced grid because, at this stage, you are optimizing: **15 different RF models × 11 training sizes × 20 folds = 3300 models!** 

## 1.4 Running the optimization

Once everything is set up, simply hit the run button, sit back, and enjoy some Machine Learning optimization!

> [!NOTE]
> On the S<sub>N</sub>Ar dataset, running this optimization on a local machine with **12 CPUs takes approximately 20 minutes**.


***


# 2. Extracting optimization results
In the `docs/utils` folder we provide a python script, `analyze_OPT_RKFOLD.py`, which extracts the best ML Model (RF in this example) for each dataset fraction. The script generates 3 folders `holdout_RMSE`, `holdout_R2` and `holdout_MAE`, where models are ranked according to the speficied metric. In this study, we prioritize selecting models that achieve the lowest **mean holdout RMSE**. 

Each folder contains three .csv files:

1. `RF_noaug.csv`: Reports the mean performance of the RF model on the train, test, and holdout sets for each dataset fraction.
2. `RF_noaug_std.csv`: Contains the standard deviation of the corresponding performance metrics.
3. `RF_FOLD_noaug.csv`: Reports per-fold performance results.

Among the reported parameters, the best RF hyperparameters per dataset fraction can be found. The optimal hyperparameters used in this example are:
```ruby
rf_hyperparams = {
    "5%": {"n_estimators": 2000, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
    "10%": {"n_estimators": 2000, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
    "20%": {"n_estimators": 2000, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 1},
    "30%": {"n_estimators": 2000, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
    "40%": {"n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1},
    "50%": {"n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1},
    "60%": {"n_estimators": 500, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1},
    "70%": {"n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1},
    "80%": {"n_estimators": 1000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1},
    "90%": {"n_estimators": 200, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1},
    "100%": {"n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1},
}
```

***


# 3. 2<sup>nd</sup> Step: Data Augmentation with Additive Gaussian Noise

The second step involves **optimizing the Additive Gaussian Noise (AGN) augmenter**. This can be done using the script: `aug_AGN_RF.py`, located in `docs/buttar_norrby` folder.

Before running the augmentation process, it is essential to configure the previously described paths: [DATA, LABELS and RESULTS](https://github.com/Tinjj/AIxChem/wiki/Workflow-%E2%80%90-2-steps-scenario#11-data-cleaning-and-cross-validation) .

## 3.1 Defining N_AUG

As discussed above, this parameter allows you to simulate different data availability. In the second step, The **N_AUG** parameter **controls the number of times each fraction of the dataset is augmented**. It is defined as a dictionary, where:

* The **keys** represent dataset fractions.
* The **values** are lists of integers, specifying how many times each fraction is augmented.

Below is the N_AUG configuration used in this study:
```ruby
N_AUG = {
    0.05: [1, 2, 3, 4, 5, 10, 20],
    0.1: [1, 2, 3, 4, 5, 10],
    0.2: [1, 2, 3, 4, 5],
    0.3: [1, 2, 3, 4],
    0.4: [1, 2, 3, 4],
    0.5: [1, 2, 3],
    0.6: [1, 2],
    0.7: [1, 2],
    0.8: [1],
    0.9: [1],
    1.0: [1],
}
```
> [!NOTE]
> A detailed explanation of why we chose this specific augmentation strategy can be found in the Supporting Information.

## 3.2 RF hyperparameters
The best combination of hyperparameters per fraction of the dataset has to be configured as a Python dictionary where the keys represent dataset fractions (similar to N_AUG), and the values are dictionaries themselves containing the hyperparameters for a Random Forest model (`random_state`, `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`).

```ruby
hyperparameters = {
    0.05: {"random_state": 42, "n_estimators": 2000, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.1: {"random_state": 42, "n_estimators": 2000, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.2: {"random_state": 42, "n_estimators": 2000, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.3: {"random_state": 42, "n_estimators": 2000, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.4: {"random_state": 42, "n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.5: {"random_state": 42, "n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.6: {"random_state": 42, "n_estimators": 500, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.7: {"random_state": 42, "n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.8: {"random_state": 42, "n_estimators": 1000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1,},
    0.9: {"random_state": 42, "n_estimators": 200, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1,},
    1.0: {"random_state": 42, "n_estimators": 2000, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1,},
}
```

## 3.3 Data Cleaning and Cross-Validation
To ensure consistency across both steps, all data cleaning operations are performed as [described above](https://github.com/Tinjj/AIxChem/wiki/Workflow-%E2%80%90-2-steps-scenario#data-cleaning-and-cross-validation) .

## 3.4 Data Augmentation
In the _transformer_ step, after applying Standard Scaling to the data, the next operation is **Data Augmentation**. The first "augmentation" is "None," which preserves a copy of the original dataset. The second augmentation is **Additive Gaussian Noise**. The optimal hyperparameters for this augmenter are found using a Grid Search. 

Here's how it's done:
```ruby
transformers=[
                
    # Standard Scaling of all columns
    preprocess.Scaler(),
                
    # Augmentation
    [
        None,
        GridOptimizer(
            AdditiveGaussianNoise,
            params={
                "n": n_aug,
                 "mu": [0],
                 "sigma": [0.1, 0.3, 0.5],
                 "random_state": [42],]
```
> [!WARNING]
> Also in this case, we used a smaller optimization grid to reduce computational expense for this example. However, it’s important to note that the effect of data augmentation is more pronounced when a larger grid is explored.

## 3.5 Defining RF

The Random Forest model can be defined as follows, using its best hyperparameters for each dataset fraction:

```ruby
models={
    "RF": regression.RandomForest(
        n_estimators=hyperparam["n_estimators"],
        max_depth=hyperparam["max_depth"],
        min_samples_split=hyperparam["min_samples_split"],
        min_samples_leaf=hyperparam["min_samples_leaf"],
        random_state=hyperparam["random_state"],)} 
```

Once the model is configured, it's time to run the augmentation process and enhancing the model performance.

> [!NOTE]
> For the S<sub>N</sub>Ar dataset, running this augmenter optimization on a local machine with **12 CPUs takes approximately 60-70 minutes**. This time may vary depending on the grid size, augmenter, and machine learning model used.

***

# 4. Extracting augmentation results
Once the second step is complete, you can use the `analyze_AUG_RKFOLD.py` Python script, located in the utils folder, to extract the augmentation results. The script generates the same folder structure as  [`analyze_OPT_RKFOLD.py`](https://github.com/Tinjj/AIxChem/wiki/Workflow-%E2%80%90-2-steps-scenario#2-extracting-optimization-results). As previously described, we prioritize selecting augmenters that achieve the lowest **mean holdout RMSE**. 

In this case, each folder contains 6.csv files:

1. `AGN_RF_noaug.csv` and `AGN_RF_aug.csv`: These report the mean performance of the RF model on the train, test, and holdout sets for both non-augmented and augmented dataset fractions.
2. `AGN_RF_noaug_std.csv` and `AGN_RF_aug_std.csv`: These contain the standard deviation of the corresponding performance metrics.
3. `AGN_RF_FOLD_noaug.csv` and `AGN_RF_FOLD_noaug.csv`: These report per-fold performance results for the non-augmented and augmented datasets.

> [!CAUTION]
> If you haven't changed the folder name between `analyze_OPT_RKFOLD.py` and `analyze_AUG_RKFOLD.py`, the augmentation results will be saved in the same folder of the optimization results.

***

# 5. Plot the results and statistical evaluation

The `visual_exploration.ipynb` notebook allows you to visualize the augmentation results in different ways and conduct two statistical tests: the t-test and the two-step TOST. Within the notebook, you only need to specify the path to the results and the evaluation metric in the respective cells.

## 5.1 Performance plot

![image](https://github.com/user-attachments/assets/7d58da62-2a0b-46a3-b807-6d706711857c)

## 5.2 Bar plot with standard deviation

![image](https://github.com/user-attachments/assets/a7b3ff66-e24b-4a90-9a67-8704146213ba)

## 5.3 Hat Plot

![image](https://github.com/user-attachments/assets/e62394b7-6447-4ff1-b395-b2e355132d1d)

## 5.4 t-Test
The t-test is used to determine whether the chosen evaluation metric of the augmented dataset is statistically better or worse than that of the non-augmented dataset for each fraction. This is a one-tailed test, meaning that **if the p-value is below 0.05, we can conclude with statistical confidence that the augmentation has significantly improved (or, conversely, worsened) the model’s performance**.

To use the relative functions, you should also specify the number of folds (20 in this example).
```ruby
# insert the path to the results 
results = Path("path/to/your/results/holdout_RMSE")
# scoring metric
metric = "holdout_RMSE"
# number of folds
n_folds = 20
```

For instance, in the case of RF on the S<sub>N</sub>Ar dataset, augmentation leads to a statistically significant improvement (p-values < 0.05) across all dataset fractions except for 5%, where the p-value is above the threshold. In most cases, the improvement is highly significant (p-values < 0.01 or even < 0.001).

![image](https://github.com/user-attachments/assets/610943f1-cbfc-4df8-ba9a-f363d372f790)

## 5.5 2-steps TOST
### 1<sup>st</sup> Step: Reaching the Plateau
In the first step, we compare the RMSE values obtained from the full non-augmented dataset (100%) with those from different fractions of the non-augmented training set.
 
To use the relative functions, you should also specify the number of folds (20 in this example).
```ruby
# insert the path to the results 
results = Path("path/to/your/results/holdout_RMSE")
# scoring metric
metric = "holdout_RMSE"
# number of folds
n_folds = 20
```
For the current example, RF on the S<sub>N</sub>Ar dataset, it can be observed that the **RMSE values from the 90% training set fraction are statistically indistinguishable (p-value < 0.05) from those of the full non-augmented dataset**. This indicates that the remaining 10% of the data does not significantly contribute to improving model accuracy.

![image](https://github.com/user-attachments/assets/7b1393bf-ee0f-49a7-bacd-e52981f7fd1d)

### 2<sup>nd</sup> Step: Dataset reduction
In this step, we compare the RMSE values obtained from the previously identified non-augmented dataset fraction (i.e., 90%) with those from different fractions of the augmented dataset.

It is crucial to specify the dataset fraction at which the performance plateau was reached:
```ruby
# fraction Plateau
best_percentage_per_model = {"RF": "90%"}
```

In this example, **we observe that the RMSE values from 90% of the non-augmented dataset are statistically indistinguishable from those obtained using 60%, 70%, and 80% of the augmented dataset (p-values < 0.05)**. This indicates that applying data augmentation with Additive Gaussian Noise allows us to achieve the same performance, statistically speaking, while using only 60% of the original dataset.
In other words, **this corresponds to a 30% reduction in required data, meaning that 99 fewer reactions need to be performed** (443 × 0.75 (0.90 - 0.60)).

![image](https://github.com/user-attachments/assets/18dcf714-aa31-493b-87ee-a2343dd58944)

> [!WARNING]
> As observed, the RMSE values from the augmented dataset fractions of 90% and 100% are statistically different from the 90% non-augmented dataset. This aligns with the results of the t-test, where we found that the improvements due to data augmentation were highly statistically significant (p-values < 0.001). However, be cautious: in cases where the t-test shows only a marginally significant difference (e.g., p-value ≈ 0.05), the TOST test might also indicate weak statistical equivalence. This is rare but can occur because the two tests assess different hypotheses—while the t-test checks for significant differences, the TOST test evaluates whether two distributions are statistically equivalent within a predefined margin.

***

# 6. Analyze augmenters

In the `utils` directory, we provide a script, `analyze_augmenters.py`, which runs an additional analysis to determine the best hyperparameters for each data fraction. This script generates a CSV file named `best_sequence.csv` with the following structure (for AGN):

| Fraction | Model | Sequence | transform_y | sigma | n |
| --- | --- | --- | --- | --- | --- |
| 5% | RF | SEQ34| True | 0.1 | 3 |
| 10% | RF | SEQ3| True | 0.2 | 2 |
| 20% | RF | SEQ23| False | 0.05 | 4 |
| ... | ...| ...| ...| ...| ...|
