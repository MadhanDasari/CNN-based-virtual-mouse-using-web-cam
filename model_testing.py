import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from data_preprocessing import preprocess_data
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def predict_gesture(model, landmarks):
    """Predict gesture based on landmarks using the trained model."""
    landmarks = np.array(landmarks).reshape(-1, 5, 3, 1)  # Reshape for CNN input (5 landmarks, x, y, z)
    prediction = model.predict(landmarks)
    return np.argmax(prediction)

if __name__ == "__main__":
    # Load preprocessed test data
    data = np.load('preprocessed_data.npz')
    X_test, y_test = data['X_test'], data['y_test']

    # Load the trained model
    model = load_model('gesture_recognition_model8.keras')

    # Initialize lists to store predictions and true labels
    y_pred = []
    y_true = []

    # Iterate over the test set to predict multiple gestures
    for i in range(len(X_test)):
        test_gesture = X_test[i].reshape(-1, 5, 3, 1)  # Reshape the gesture for model input
        predicted_label_index = predict_gesture(model, test_gesture)  # Predict the gesture
        y_pred.append(predicted_label_index)
        y_true.append(y_test[i])

        print(f"Sample {i+1} - Predicted Gesture: {predicted_label_index}, Actual Gesture: {y_test[i]}")

    # Calculate overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nOverall Accuracy: {accuracy:.2f}")

    # Print confusion matrix for more insight
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    # Print classification report for precision, recall, and F1 score
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
