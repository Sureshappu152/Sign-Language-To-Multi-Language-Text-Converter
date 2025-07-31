import time
import cv2
import numpy as np
import mediapipe as mp
import threading
import gradio as gr
from tensorflow.keras.models import load_model
from deep_translator import GoogleTranslator
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

# === Load Model ===
model = load_model('action3.h5')
actions = np.array([
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y",
    "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "Alright", "Bicycle", "Bus", "camera", "Cat", "Child", "cold", "Computer", "cool", "deep",
    "dirty", "Doctor", "Fan", "fast", "Fish", "Friend", "Good Evening", "Good Morning", "Happy", "he",
    "heavy", "Hello", "high", "Horse", "How are you", "I", "India", "Laptop", "light", "low",
    "money", "new", "Peace", "Police", "radio", "Sad", "School", "she", "soft", "Soldier",
    "Street", "strong", "Teacher", "Television", "they", "Today", "Tomorrow", "weak", "Yesterday", "you"
])

# === Load T5 Model ===
t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")
t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")

# === MediaPipe Setup ===
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

sequence = []
sentence = []
l=[]
threshold = 0.8
translator = GoogleTranslator()

# === Helper Functions ===
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

def extract_keypoints(results):
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark])\
        .flatten() if results.left_hand_landmarks else np.zeros(63)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark])\
        .flatten() if results.right_hand_landmarks else np.zeros(63)
    return np.concatenate([lh, rh])

# === Generate Sentence from Words using T5 ===
def generate_sentence_t5(word_list):
    input_text = "rearrange the words: " + ' '.join(word_list)
    inputs = t5_tokenizer.encode(input_text, return_tensors="pt", max_length=50, truncation=True)
    outputs = t5_model.generate(inputs, max_length=50, num_beams=5, early_stopping=True)
    sentence = t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

    return sentence

# === Prediction Loop ===
def run_prediction():
    global sequence, sentence
    full_sentence = []

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        return "Could not open webcam", "", "", ""

    model.predict(np.zeros((1, 30, 126)))  #to ignore the initial large latency-to counter attack
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:

            ret, frame = cap.read()
            if not ret:
                break

            image, results = mediapipe_detection(frame, holistic)
            draw_styled_landmarks(image, results)

            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]

            if len(sequence) == 30:
                start_time = time.time()
                res = model.predict(np.expand_dims(sequence, axis=0))[0]
                end_time = time.time()
                latency = (end_time - start_time) * 1000  # Convert to milliseconds
                l.append(latency)
                print(f"Prediction Latency: {latency:.2f} ms")
                if res[np.argmax(res)] > threshold:
                    predicted_word = actions[np.argmax(res)]
                    if len(sentence) == 0 or predicted_word != sentence[-1]:
                        sentence.append(predicted_word)
                        full_sentence.append(predicted_word)

                if len(sentence) > 5:
                    sentence = sentence[-5:]

            # Display recognized words
            cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
            cv2.putText(image, ' '.join(sentence), (3, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow('OpenCV Feed - Press q to stop', image)



            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Average Latency: " , np.mean(np.array(l)))

    # Generate final sentence
    english_raw = ' '.join(full_sentence)
    try:
        generated_sentence = generate_sentence_t5(full_sentence)
        hindi = GoogleTranslator(source='auto', target='hi').translate(generated_sentence)
        tamil = GoogleTranslator(source='auto', target='ta').translate(generated_sentence)
    except Exception as e:
        print("Translation error:", e)
        generated_sentence = english_raw
        hindi = "Translation Error"
        tamil = "Translation Error"

    return english_raw, generated_sentence, hindi, tamil

# === Gradio UI ===
with gr.Blocks() as demo:
    gr.Markdown("Sign Language to Sentence Generator and Multilingual Translator")

    english_raw_box = gr.Textbox(label="Predicted English Words")
    sentence_box = gr.Textbox(label="Formed English Sentence")
    hindi_box = gr.Textbox(label="In Hindi Translation")
    tamil_box = gr.Textbox(label="In Tamil Translation")

    btn = gr.Button("Start Prediction")
    btn.click(fn=run_prediction, outputs=[english_raw_box, sentence_box, hindi_box, tamil_box])

demo.launch(share=True)
