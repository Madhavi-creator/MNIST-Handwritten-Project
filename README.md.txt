# MNIST Handwritten Digit Classification

Classifies handwritten digits (0-9) using a Random Forest, with a Streamlit app.

## Steps
1. Loaded and explored the MNIST dataset (70,000 images, 28 x 28)
2. Normalized and flattened the images
3. Trained a Random Forest classifier
4. Evaluated with accuracy, classification report and confusion matrix
5. Saved the model and built a Streamlit app

## Result
Test accuracy: 91.55%

![Confusion Matrix](images/confusion_matrix.png)

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```