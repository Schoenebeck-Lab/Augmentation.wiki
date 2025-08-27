The example.ipynb notebook provides a comprehensive overview of how to use AIxChem's pipeline

***

# 1. Dataset class
The Dataset class is the core of the pipeline, providing a convenient way to handle X and y data simultaneously. It includes:

1. **Data Cleaning Functions**: Methods for dropping rows/columns and performing correlation analysis.
2. **Exploratory Data Analysis (EDA)**: The `summary()` function generates a table with key statistics for each feature (e.g., data type, unique values, missing values, mean, standard deviation, min, max, and more).
3. Utility Functions: Includes **saving methods** (export to Excel or CSV), **magic methods** for easy dataset concatenation, and functions for data splitting and other operations.

***

# 2. Transformer Class
The Transformer class provides a quick way to apply transformations such as **Standard Scaling, Min-Max Scaling, and One-Hot Encoding** to a dataset. It also includes functions for performing **data augmentation** on numerical descriptor datasets (e.g., physicochemical descriptors). As detailed in the paper "Probing Data Augmentation in AI-Based Predictions of Chemical Reactivity", four augmentation techniques were investigated.

All of these augmenters will generate augmented instances and add them to the dataset, returning the augmented dataset (original + augmented). Additional tools for counter-computational tests, such as `AGN_Y_Shuffler()`and `DuplicateData()`, are also available.

## 2.1 Additive Gaussian Noise

Key parameters:
1.	`n` (**default: 1**): Number of times the dataset is augmented.
2.	`mu` (**default: 0**): Mean of the Gaussian distribution. By definition, Additive Gaussian Noise has mu = 0, meaning noise is centered around the original values.
3.	`sigma` (**default: 0.1**): Standard deviation of the Gaussian distribution.
4.	`transform_X` (default: `True`): Determines whether to augment X (features/descriptors).
5.	`transform_y` (default: `False`): Determines whether to augment y (labels).
6.	`random_state`: Controls reproducibility of the noise.

## 2.2 Nearest Neighbour Synthetic Minority Oversampling Technique (NNSMOTE)

Key parameters:
1. `n` (**default: 1**): Number of times the dataset is augmented.
2. `transform_y` (default: `False`): Determines whether to augment y (labels).
3. `task`: The augmentation process differs based on the type of task. For _classification_, the nearest neighbor must belong to the same class as the original data point. For _regression_, this constraint does not apply.
4. `random_state`: Controls reproducibility of the noise.

## 2.3 Tabular Variational AutoEncoder (TVAE)[^1]

For this Generative augmenter we investigated the following parameters: `n` (Number of times the dataset is augmented), `epochs`, `decompress_dims`, `embedding_dim`, `l2scale`, `random_state`. A nice and comprehensive description of these parameters can be found in the original repository
[Sythetic Data Vault: TVAE](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/tvaesynthesizer).

## 2.4 Conditional Tabular Generative Adversarial Networks (CTGAN)[^1]
For this Generative augmenter we investigated the following parameters: `n` (Number of times the dataset is augmented), `epochs`, `enforce_rounding`, `embedding_dim`, `discriminator_dim`, `generator_dim`,  and `random_state`. A nice and comprehensive description of these parameters can be found in the original repository [Sythetic Data Vault: CTGAN](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/ctgansynthesizer).

***

# 3. Validator Class 
The Validator class allows you to generate splits of a dataset object. It also supports using scikit-learn validators, such as **KFold** and **RepeatedKFold**. Additionally, it enables parallel execution of each fold in the validation process, instead of iterating sequentially with a for loop.

***

# 4. Optimizer Class
The Optimizer class provides a flexible framework for hyperparameter optimization in augmenters and machine learning workflows. It's designed to systematically evaluate model performance across different parameter combinations, helping users find optimal configurations for their models.

Features:
1. **Grid-based Parameter Exploration**: Generates all possible combinations from parameter spaces
2. **Model Instantiation**: Creates model instances with different parameter configurations
3. **Results Tracking**: Stores and aggregates cross-validation metrics across parameter sets
4. **Flexible Scoring**: Supports customizable evaluation metrics and optimization directions

***

# 5. Model Class
The AIxChem models module provides a unified framework for machine learning algorithms across multiple tasks. The core Model class defines a consistent interface that all implementations follow, with standardized methods for training, prediction, and evaluation. The system supports three tasks:

1.	**Regression**: A comprehensive collection of algorithms from simple linear models to advanced ensemble methods
2.	**Classification**: Various classifiers with consistent metric reporting and evaluation
3.	**Decomposition**: Dimensionality reduction techniques like PCA, t-SNE and UMAP

Models wrap established implementations from **scikit-learn** and **Keras** while providing a consistent AIxChem interface. The neural network implementation offers a flexible architecture with customizable layers, activation functions, and training parameters. See example.ipynb for usage demonstrations.

***

# 6. Other Classes
The framework also includes:

1. **Test Class**: A utility pipeline for generating synthetic data for testing purposes.
2. **Plot Class**: Defines parameters for scatter plots, annotations and general plotting.


***

[^1]: Lei Xu, Maria Skoularidou, Alfredo Cuesta-Infante, Kalyan Veeramachaneni. Modeling Tabular data using Conditional GAN. NeurIPS, 2019.