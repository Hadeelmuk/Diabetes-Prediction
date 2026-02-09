"""
CT118-3-3 Optimisation and Deep Learning
Individual Assignment - Step 1: Dataset Understanding

This script performs initial exploratory data analysis on the phishing website
detection dataset to understand its structure and characteristics.
"""

import pandas as pd
import numpy as np

# ============================================================================
# Step 1.1: Load the Dataset
# ============================================================================
print("=" * 80)
print("STEP 1: DATASET UNDERSTANDING")
print("=" * 80)

# Load the dataset from local directory
print("\n[1.1] Loading dataset from local directory...")
df = pd.read_csv('phishing_site_urls.csv')

print(f"[OK] Dataset loaded successfully!")

# ============================================================================
# Step 1.2: Display Dataset Shape
# ============================================================================
print("\n[1.2] Dataset Shape:")
print("-" * 80)
print(f"Shape: {df.shape}")
print(f"  - Number of samples (rows): {df.shape[0]:,}")
print(f"  - Number of features (columns): {df.shape[1]}")

# ============================================================================
# Step 1.3: Display Columns and Data Types
# ============================================================================
print("\n[1.3] Dataset Columns and Data Types:")
print("-" * 80)
print(f"Columns: {list(df.columns)}")
print(f"\nData Types:")
print(df.dtypes)
print(f"\nDetailed Column Information:")
for col in df.columns:
    print(f"  - {col}: {df[col].dtype}")

# ============================================================================
# Step 1.4: Identify Target Variable
# ============================================================================
print("\n[1.4] Target Variable Identification:")
print("-" * 80)

# The target variable is 'Label'
target_variable = 'Label'
print(f"Target Variable: '{target_variable}'")

# Display unique values and their distribution
print(f"\nUnique values in '{target_variable}':")
unique_values = df[target_variable].unique()
print(f"  {unique_values}")

print(f"\nClass Distribution:")
class_counts = df[target_variable].value_counts()
print(class_counts)
print(f"\nClass Proportions:")
class_proportions = df[target_variable].value_counts(normalize=True) * 100
for label, prop in class_proportions.items():
    print(f"  {label}: {prop:.2f}%")

# Check for missing values
print(f"\nMissing Values:")
missing_values = df.isnull().sum()
print(missing_values)
if missing_values.sum() == 0:
    print("  [OK] No missing values found in the dataset")

# ============================================================================
# Step 1.5: Define the Task
# ============================================================================
print("\n[1.5] Task Definition:")
print("-" * 80)
print("Task Type: Binary Classification")
print(f"  - Objective: Classify URLs as either 'good' (legitimate) or 'bad' (phishing)")
print(f"  - Input: URL strings")
print(f"  - Output: Binary label ('good' or 'bad')")
print(f"  - This is a supervised learning problem with categorical target variable")

# ============================================================================
# Step 1.6: Why Deep Learning is Suitable for Phishing Detection
# ============================================================================
print("\n[1.6] Why Deep Learning is Suitable for Phishing Detection:")
print("-" * 80)
print("""
Deep learning is particularly well-suited for phishing website detection due to:

1. **Automatic Feature Extraction**:
   - URLs contain complex patterns (domain structure, path length, special characters,
     subdomain patterns) that are difficult to manually engineer
   - Deep neural networks can automatically learn hierarchical representations from
     raw URL strings or extracted features

2. **Non-linear Pattern Recognition**:
   - Phishing URLs often exhibit subtle, non-linear patterns that traditional
     machine learning models may miss
   - Deep learning models excel at capturing complex, non-linear relationships
     between features

3. **Scalability**:
   - With 549,346 samples, the dataset is sufficiently large to train deep models
     without severe overfitting
   - Deep learning models can leverage large datasets effectively

4. **Feature Interaction Learning**:
   - Deep networks can learn interactions between multiple URL characteristics
     (e.g., domain length + presence of IP address + path complexity)
   - These interactions are crucial for accurate phishing detection

5. **Adaptability**:
   - Phishing techniques evolve continuously; deep learning models can adapt to
     new patterns through retraining
   - Transfer learning and fine-tuning enable adaptation to emerging threats

6. **Representation Learning**:
   - Techniques like word embeddings (for URL tokens) or character-level CNNs/LSTMs
     can capture semantic and structural patterns in URLs
   - These learned representations often outperform hand-crafted features

7. **End-to-End Learning**:
   - Deep learning enables end-to-end optimization from raw input to classification,
     potentially discovering optimal feature transformations automatically
""")

# ============================================================================
# Additional Exploratory Information
# ============================================================================
print("\n[Additional] Sample Data Preview:")
print("-" * 80)
print("First 5 samples:")
print(df.head())
print("\nLast 5 samples:")
print(df.tail())

print("\n" + "=" * 80)
print("STEP 1 COMPLETE: Dataset understanding analysis finished.")
print("=" * 80)

