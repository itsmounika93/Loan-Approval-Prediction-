#!/usr/bin/env python
# coding: utf-8

# ## Building an Artificial Neural Network(ANN) using Keras for Loan Approval Prediction
# 
# **Introduction**
# 
# This project demonstrates how to build an Artificial Neural Network (ANN) using Keras to predict loan approval status. The objective is to develop a model that can determine whether a loan application should be approved or rejected based on applicant details such as income, credit history, education, and employment status.
# 
# Loan approval prediction is a real-world classification problem widely used in banking and financial institutions to automate decision-making and reduce risk.
# 
# **What is an Artificial Neural Network (ANN)?**
# 
# An **Artificial Neural Network (ANN)** is a machine learning model inspired by the human brain. It consists of interconnected nodes (neurons) that process data and learn patterns.
# 
# **Key Components** 
# 
# **Neurons (Nodes)**: Basic processing units that take input and produce output
# Layers: Organized structure of neurons
# **Weights**: Strength of connections between neurons
# **Activation Functions**: Help the model learn non-linear relationships
# 
# **Types of Layers**:
# **Input Layer**: Takes input features (loan data)
# **Hidden Layers**: Learn complex patterns in data
# **Output Layer**: Produces final prediction (Approved / Rejected)
# 
# In this notebook, we build an ANN model for a **binary classification problem**: Loan Approval Prediction.

# ## Step 1: Import Required Libraries
# We'll use:
# 
# - **NumPy**: For numerical computations 
# - **Pandas**: For data manipulation
# - **Matplotlib/Seaborn**: For visualization
# - **Scikit-learn**: For data preprocessing and evaluation
# - **Keras**: High-level neural network API (part of TensorFlow)
# 

# In[3]:


# Import essential libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import Keras and TensorFlow
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Import scikit-learn utilities
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Set random seeds for reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

# Configure plot settings
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')

print("Libraries imported successfully!")
print(f"TensorFlow version: {tf.__version__}")


# In[5]:


get_ipython().system('pip install tensorflow')


# ## Step 2: Load and Explore the Dataset
# 
# The dataset contains information about loan applicants, 
# including demographic and financial details such as income, 
# credit history, and employment status. 
# The target variable is Loan_Status, which indicates whether a loan is approved or not.
# 
# **During exploration, we analyzed**:
# 
# - Data structure and types
# - Missing values
# - Statistical distribution
# - Categorical feature distribution
# 
# This step is crucial to understand the data before applying preprocessing and building the ANN model.

# In[1]:


import pandas as pd

# Load dataset
df = pd.read_csv("loan_data.csv")

print("Dataset Loaded Successfully!\n")

# Display first 5 rows
df.head()


# In[3]:


df.info()


# In[5]:


df.describe()


# ## Step 3: Data Preprocessing
# 
# ### Why Preprocessing is Important:
# 
# 1. **Feature Scaling**: Neural networks perform better when features are on similar scales
# 2. **Train-Test Split**: Prevents overfitting and allows proper evaluation
# 3. **Handling Missing Values**: Ensures data quality
# 
# ### StandardScaler Explanation:
# 
# Standardization transforms features to have:
# - **Mean = 0**
# - **Standard Deviation = 1**
# 
# Formula: `z = (x - μ) / σ`
# 
# Where:
# - x = original value
# - μ = mean
# - σ = standard deviation

# In[14]:


# ==============================
# STEP 1: IMPORT LIBRARIES
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ==============================
# STEP 2: LOAD DATASET
# ==============================
df = pd.read_csv("loan_data.csv")

print("Dataset Loaded!\n")
print(df.head())


# ==============================
# STEP 3: HANDLE MISSING VALUES
# ==============================
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

print("\nMissing values handled!")


# ==============================
# STEP 4: DROP UNNECESSARY COLUMN
# ==============================
df.drop("Loan_ID", axis=1, inplace=True)


# ==============================
# STEP 5: FIX DEPENDENTS COLUMN
# ==============================
df['Dependents'] = df['Dependents'].replace('3+', 3)
df['Dependents'] = df['Dependents'].astype(int)


# ==============================
# STEP 6: ENCODE CATEGORICAL DATA
# ==============================
le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

print("\nEncoding done!")


# ==============================
# STEP 7: SPLIT FEATURES & TARGET
# ==============================
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]


# ==============================
# STEP 8: TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# STEP 9: FEATURE SCALING
# ==============================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==============================
# STEP 10: BUILD ANN MODEL
# ==============================
model = Sequential([
    Input(shape=(X_train_scaled.shape[1],)),

    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(32, activation='relu'),
    Dropout(0.3),

    Dense(16, activation='relu'),

    Dense(1, activation='sigmoid')
])


# ==============================
# STEP 11: COMPILE MODEL
# ==============================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()


# ==============================
# STEP 12: TRAIN MODEL
# ==============================
early_stopping = EarlyStopping(patience=10, restore_best_weights=True)

checkpoint = ModelCheckpoint(
    "best_model.keras",
    save_best_only=True
)

history = model.fit(
    X_train_scaled,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping, checkpoint]
)


# ==============================
# STEP 13: EVALUATE MODEL
# ==============================
y_pred = (model.predict(X_test_scaled) > 0.5).astype(int)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# ==============================
# STEP 14: PLOT GRAPHS
# ==============================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Accuracy Graph")
plt.legend()
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Loss Graph")
plt.legend()
plt.show()


# ==============================
# STEP 15: PREDICT NEW DATA
# ==============================
new_customer = [[
    1, 1, 0, 1, 0, 5000, 2000, 150, 360, 1, 2
]]

new_df = pd.DataFrame(new_customer, columns=X.columns)

new_scaled = scaler.transform(new_df)

pred = model.predict(new_scaled)[0][0]

print("\nPrediction Result:")
print("Loan Approved" if pred > 0.5 else "Loan Rejected")


# ==============================
# STEP 16: SAVE MODEL
# ==============================
model.save("loan_ann_model.keras")
print("\nModel saved successfully!")



# ## Step 4: Build the ANN Model Architecture
# 
# ### Model Architecture Concepts:
# 
# #### 1. **Sequential Model**
# A linear stack of layers where output from one layer feeds into the next.
# 
# #### 2. **Dense Layer (Fully Connected Layer)**
# Every neuron in the layer is connected to every neuron in the previous layer.
# 
# Mathematical operation: `output = activation(dot(input, weights) + bias)`
# 
# #### 3. **Activation Functions**
# 
# - **ReLU (Rectified Linear Unit)**: `f(x) = max(0, x)`
#   - Introduces non-linearity
#   - Helps with vanishing gradient problem
#   - Most commonly used for hidden layers
# 
# - **Sigmoid**: `f(x) = 1 / (1 + e^(-x))`
#   - Outputs values between 0 and 1
#   - Perfect for binary classification output
# 
# #### 4. **Dropout Layer**
# Randomly sets a fraction of input units to 0 during training, which helps prevent overfitting.
# 
# #### 5. **Batch Normalization**
# Normalizes the inputs of each layer, leading to faster training and better performance.
# 
# ### Our Architecture:
# 
# ```
# Input (8 features)
#     ↓
# Dense(16) + ReLU + BatchNorm + Dropout(0.3)
#     ↓
# Dense(8) + ReLU + BatchNorm + Dropout(0.3)
#     ↓
# Dense(4) + ReLU + Dropout(0.2)
#     ↓
# Dense(1) + Sigmoid
#     ↓
# Output (probability: 0 to 1)
# ```

# In[17]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization

# Create the ANN model
model = Sequential([
    
    # Input Layer
    Input(shape=(X_train_scaled.shape[1],)),
    
    # Hidden Layer 1
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    
    # Hidden Layer 2
    Dense(32, activation='relu'),
    Dropout(0.3),
    
    # Hidden Layer 3
    Dense(16, activation='relu'),
    
    # Output Layer
    Dense(1, activation='sigmoid')
])


# In[19]:


model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# In[21]:


model.summary()


# ## Step 5: Compile the Model
# 
# ### Compilation Concepts:
# 
# #### 1. **Optimizer: Adam**
# Adaptive Moment Estimation - combines the best properties of AdaGrad and RMSProp optimizers.
# 
# **Key Features:**
# - Adaptive learning rates for each parameter
# - Computationally efficient
# - Well-suited for large datasets
# 
# **Learning Rate**: Controls how much to change the model in response to error
# - Too high: May overshoot optimal solution
# - Too low: Training takes too long
# 
# #### 2. **Loss Function: Binary Crossentropy**
# Measures the performance of a classification model whose output is a probability between 0 and 1.
# 
# Formula: `Loss = -[y*log(ŷ) + (1-y)*log(1-ŷ)]`
# 
# Where:
# - y = actual label (0 or 1)
# - ŷ = predicted probability
# 
# #### 3. **Metrics: Accuracy**
# Percentage of correct predictions: `Accuracy = Correct Predictions / Total Predictions`

# In[27]:


# Define the optimizer with custom learning rate
from tensorflow.keras.optimizers import Adam
optimizer = Adam(learning_rate=0.001)

# Compile the model
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',  # For binary classification
    metrics=['accuracy']  # Track accuracy during training
)

print("Model compiled successfully!")
print("\nOptimizer: Adam (learning_rate=0.001)")
print("Loss Function: Binary Crossentropy")
print("Metrics: Accuracy")


# ## Step 6: Define Callbacks
# 
# ### Callback Concepts:
# 
# Callbacks are functions that can be applied at certain stages of the training process.
# 
# #### 1. **EarlyStopping**
# Stops training when a monitored metric has stopped improving.
# 
# **Parameters:**
# - `monitor`: Metric to watch (e.g., 'val_loss')
# - `patience`: Number of epochs with no improvement after which training stops
# - `restore_best_weights`: Restores model weights from the epoch with the best value
# 
# **Benefits:**
# - Prevents overfitting
# - Saves training time
# - Automatically finds optimal training duration
# 
# #### 2. **ModelCheckpoint**
# Saves the model after every epoch (or when improvement is detected).
# 
# **Parameters:**
# - `filepath`: Path where to save the model
# - `save_best_only`: Only save when the model is better than previous best
# - `monitor`: Metric to monitor for improvement

# In[30]:


from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Early Stopping Callback
early_stopping = EarlyStopping(
    monitor='val_loss',        # Watch validation loss
    patience=10,               # Wait 10 epochs before stopping
    restore_best_weights=True  # Restore best weights
)

# Model Checkpoint Callback
checkpoint = ModelCheckpoint(
    filepath='best_model.keras',  # Save model file
    monitor='val_loss',           # Monitor validation loss
    save_best_only=True,          # Save only best model
    verbose=1                     # Show when model is saved
)

print("Callbacks defined successfully!")


# In[32]:


history = model.fit(
    X_train_scaled,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping, checkpoint]
)


# ## Step 7: Train the Model
# 
# ### Training Concepts:
# 
# #### 1. **Epochs**
# One complete pass through the entire training dataset.
# - More epochs = more learning opportunities
# - Too many epochs = overfitting risk
# 
# #### 2. **Batch Size**
# Number of samples processed before updating model weights.
# 
# **Trade-offs:**
# - Smaller batches: More frequent updates, more noise, slower
# - Larger batches: Less noise, faster, may miss optimal solution
# 
# Common sizes: 16, 32, 64, 128
# 
# #### 3. **Validation Split**
# Percentage of training data used for validation during training.
# - Helps monitor overfitting
# - Provides unbiased evaluation during training
# 
# #### 4. **Training Process:**
# 
# For each epoch:
# 1. **Forward Pass**: Input → Hidden Layers → Output
# 2. **Loss Calculation**: Compare predictions with actual labels
# 3. **Backward Pass**: Calculate gradients (how much each weight contributed to error)
# 4. **Weight Update**: Adjust weights using optimizer
# 5. **Validation**: Evaluate on validation set (no weight updates)

# In[35]:


print("Starting Model Training...\n")

history = model.fit(
    X_train_scaled,          # Training features
    y_train,                 # Training labels
    epochs=100,              # Maximum number of epochs
    batch_size=32,           # Batch size
    validation_split=0.2,    # 20% validation data
    callbacks=[early_stopping, checkpoint],  # Callbacks
    verbose=1                # Show progress
)

print("\nTraining Completed!")


# ## Step 8: Visualize Training History
# 
# ### Understanding Training Curves:
# 
# #### 1. **Loss Curves**
# - **Decreasing loss**: Model is learning
# - **Training loss << Validation loss**: Overfitting
# - **Both losses high**: Underfitting
# - **Both losses decreasing together**: Good learning
# 
# #### 2. **Accuracy Curves**
# - **Increasing accuracy**: Model improving
# - **Training accuracy >> Validation accuracy**: Overfitting
# - **Both accuracies plateauing**: Model has converged
# 
# #### 3. **Ideal Scenario:**
# - Training and validation curves move together
# - Minimal gap between them
# - Smooth improvement over epochs

# In[38]:


# Extract training history
train_loss = history.history['loss']
val_loss = history.history['val_loss']
train_acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
epochs_range = range(1, len(train_loss) + 1)

# Create visualization
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Plot Loss
axes[0].plot(epochs_range, train_loss, 'b-', label='Training Loss', linewidth=2)
axes[0].plot(epochs_range, val_loss, 'r-', label='Validation Loss', linewidth=2)
axes[0].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss (Binary Crossentropy)', fontsize=12)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Plot Accuracy
axes[1].plot(epochs_range, train_acc, 'b-', label='Training Accuracy', linewidth=2)
axes[1].plot(epochs_range, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
axes[1].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Accuracy', fontsize=12)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Total epochs trained: {len(train_loss)}")
print(f"Final training loss: {train_loss[-1]:.4f}")
print(f"Final validation loss: {val_loss[-1]:.4f}")
print(f"Final training accuracy: {train_acc[-1]:.4f}")
print(f"Final validation accuracy: {val_acc[-1]:.4f}")


# ## Step 9: Evaluate on Test Data
# 
# ### Evaluation Metrics:
# 
# #### 1. **Confusion Matrix**
# A table showing actual vs predicted classifications:
# 
# ```
#                 Predicted
#               No    Yes
# Actual  No   TN    FP
#         Yes  FN    TP
# ```
# 
# - **TN (True Negative)**: Correctly predicted no diabetes
# - **TP (True Positive)**: Correctly predicted diabetes
# - **FN (False Negative)**: Predicted no diabetes, but has diabetes (Type II error)
# - **FP (False Positive)**: Predicted diabetes, but doesn't have it (Type I error)
# 
# #### 2. **Classification Metrics:**
# 
# - **Precision**: TP / (TP + FP)
#   - Of all predicted positives, how many are actually positive?
#   - Important when false positives are costly
# 
# - **Recall (Sensitivity)**: TP / (TP + FN)
#   - Of all actual positives, how many did we catch?
#   - Important when false negatives are costly
# 
# - **F1-Score**: 2 * (Precision * Recall) / (Precision + Recall)
#   - Harmonic mean of precision and recall
#   - Balances both metrics
# 
# - **Accuracy**: (TP + TN) / (TP + TN + FP + FN)
#   - Overall correctness

# In[41]:


from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Predict on test data
y_pred_prob = model.predict(X_test_scaled)
y_pred = (y_pred_prob > 0.5).astype(int)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# In[43]:


# Evaluate on test set
print("Evaluating model on test data...\n")
test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)

print("="*70)
print("TEST SET RESULTS")
print("="*70)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print("="*70)


# ## Step 10: Make Predictions and Analyze Results
# 
# In this step, the trained ANN model is used to make predictions on unseen test data.
# 
#  - The model outputs probabilities between 0 and 1
#  - A threshold of 0.5 is used:
#  - If probability > 0.5 → Loan Approved (1)
#  - Else → Loan Rejected (0)
# 
# The predictions are then compared with actual values to analyze model performance.
# 

# In[46]:


# Predict probabilities
y_pred_prob = model.predict(X_test_scaled)

# Convert probabilities to class labels (0 or 1)
y_pred = (y_pred_prob > 0.5).astype(int)

# compare actual vs predivted
print("\nSample Predictions:")
print("="*50)
print("Actual  |  Predicted  |  Probability")
print("="*50)

# Convert y_test to numpy array (IMPORTANT FIX)
y_test_array = y_test.values

for i in range(10):
    print(f"{y_test_array[i]}        |     {y_pred[i][0]}      |   {y_pred_prob[i][0]:.4f}")


# ## Step 11: Confusion Matrix Visualization
# 
# The confusion matrix visualization provides a graphical representation of the model’s performance.
# 
#  - Each cell shows the number of predictions for a specific combination of actual and            predicted values
#  - Diagonal values represent correct predictions
#  - Off-diagonal values represent errors
# 
# This helps in understanding how well the model distinguishes between loan approval and rejection cases.

# In[51]:


from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot
plt.figure(figsize=(6,5))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.colorbar()

# Labels
classes = ['Rejected', 'Approved']
tick_marks = range(len(classes))

plt.xticks(tick_marks, classes)
plt.yticks(tick_marks, classes)

# Add numbers inside boxes
for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')

plt.show()


# ## Step 12: Detailed Classification Report
# 
# The classification report provides detailed performance metrics of the model, including:
# 
#  - **Precision**:
# Measures how many predicted approvals are actually correct
#  - **Recall**:
# Measures how many actual approvals were correctly identified
#  - **F1-Score**:
# Harmonic mean of precision and recall
#  - **Support**:
# Number of actual samples for each class
# 
# These metrics help evaluate the model beyond simple accuracy.

# In[54]:


from sklearn.metrics import classification_report

# Generate classification report
report = classification_report(y_test, y_pred)

print("Classification Report:\n")
print(report)

report_dict = classification_report(y_test, y_pred, output_dict=True)

import pandas as pd
report_df = pd.DataFrame(report_dict).transpose()

print(report_df)


# ## Step 13: Making Predictions on New Data
# 
# ### How to Use the Model for Prediction:
# 
# 1. Prepare new data in the same format as training data
# 2. Apply the same scaling transformation
# 3. Use `model.predict()` to get probability
# 4. Apply threshold (0.5) to convert to binary prediction

# In[57]:


import pandas as pd

# Example new customer data (must match training features)
new_customer = [[
    1, 1, 0, 1, 0, 5000, 2000, 150, 360, 1, 2
]]

# Convert to DataFrame with same column names
new_customer_df = pd.DataFrame(new_customer, columns=X.columns)

# Apply same scaling
new_customer_scaled = scaler.transform(new_customer_df)

# Predict probability
prediction_prob = model.predict(new_customer_scaled)[0][0]

# Convert to class (0 or 1)
prediction_class = int(prediction_prob > 0.5)

# Display result
print("\n" + "="*60)
print("LOAN APPROVAL PREDICTION")
print("="*60)

print(f"Probability: {prediction_prob:.4f} ({prediction_prob*100:.2f}%)")

if prediction_class == 1:
    print("✅ Loan Approved")
else:
    print("❌ Loan Rejected")

print("="*60)


# ## Step 14: Save and Load the Model
# 
# ### Model Persistence:
# 
# You can save trained models for later use:
# 
# 1. **Save entire model**: Architecture + weights + optimizer state
# 2. **Save only weights**: Just the learned parameters
# 3. **SavedModel format**: TensorFlow's recommended format

# In[62]:


# Save full model (architecture + weights + optimizer)
model.save("loan_ann_model.keras")

print("Model saved successfully!")

#load the saved model
from tensorflow.keras.models import load_model

loaded_model = load_model("loan_ann_model.keras")

print("Model loaded successfully!")

#use loaded model for prediction
prediction = loaded_model.predict(new_customer_scaled)[0][0]

print("Loaded Model Prediction:", "Approved" if prediction > 0.5 else "Rejected")



#  ## Summary and Key Takeaways
#  ## What We Learned:
# 1. **Data Preprocessing**:
#  - Handling missing values is essential for clean data
#  - Feature scaling is crucial for neural networks
#  - Train-test split helps evaluate model performance properly
#  - StandardScaler normalizes input features
# 2. **Model Architecture**:
#  - Sequential model is used to build ANN
#  - Dense layers form fully connected neural networks
#  - Dropout and BatchNormalization prevent overfitting
#  - ReLU activation is used in hidden layers
#  - Sigmoid activation is used for binary classification (Loan Approved/Rejected)
# 3.  **Training**:
#  - Adam optimizer improves learning efficiency
#  - Binary crossentropy is suitable for binary classification
#  - EarlyStopping prevents overfitting
#  - ModelCheckpoint saves the best model
#  - Batch size and epochs impact model performance
# 4. **Evaluation**:
#  - Confusion matrix shows prediction results clearly
#  - Precision, Recall, and F1-score provide detailed performance insights
#  - Accuracy measures overall correctness
#  - Training curves help detect overfitting and underfitting
# ## Next Steps to Improve:
# 1. **Hyperparameter Tuning**:
#  - Try different ANN architectures
#  - Adjust learning rate
#  - Experiment with dropout rates
#  - Tune batch size and epochs
# 2. **Advanced Techniques**:
#  - Use cross-validation for better evaluation
#  - Apply learning rate scheduling
#  - Try ensemble models for improved accuracy
# 3. **Feature Engineering**:
#  - Create new meaningful features
#  - Handle missing values more effectively
#  - Remove outliers for better performance
# ## Resources for Further Learning:
#  - Keras Documentation: https://keras.io/
#  - TensorFlow Tutorials: https://www.tensorflow.org/tutorials
#  - Deep Learning Book by Ian Goodfellow
#  - Neural Networks and Deep Learning by Michael Nielsen

# In[ ]:




