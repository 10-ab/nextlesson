import os
import json
import shutil
from pathlib import Path
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash, session, send_from_directory
from flask_pymongo import PyMongo
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import cv2
import PIL.Image
from ultralytics import YOLO
from openpyxl import Workbook, load_workbook
import google.generativeai as genai

# --- Import your custom modules ---
from college_predictor.predictor import train_admission_model, predict_admission_probability

# --- 1. SETUP AND CONFIGURATION ---
load_dotenv()
app = Flask(__name__)

# Folder Configurations
UPLOAD_FOLDER = 'static/uploads'
IMAGE_FOLDER = os.path.join(os.getcwd(), 'confirm_images')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(IMAGE_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = os.getenv("SECRET_KEY", "a_default_secret_key_for_development")
app.config["MONGO_URI"] = os.getenv('MONGO_URI')

# Initialize external services and models
try:
    mongo = PyMongo(app)
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    vision_model = genai.GenerativeModel("gemini-1.5-pro-latest")
    yolo_model = YOLO("model/rectangle_yolo_model.pt")
except Exception as e:
    print(f"CRITICAL ERROR: Could not initialize services or models: {e}")

# Global variables for passing data between OMR routes (A more advanced app might use sessions)
total_marks = None
wrong_answers = None
roll_num = None

# --- 2. HELPER FUNCTIONS (YOUR OMR LOGIC) ---
# IMPORTANT: Paste your complete, working OMR helper functions here.
# The functions below are placeholders for your logic.

def get_label(image_path, model):
    # Your full get_label logic here...
    print("Simulating get_label...")
    return "0 0.25 0.5 0.1 0.8\n1 0.75 0.5 0.2 0.2" # Placeholder return

def final_answers(image_path, labels):
    # Your full final_answers logic here...
    print("Simulating final_answers...")
    return ['A', 'B', 'C', 'D'] * 10 # Placeholder return: 40 answers

def find_rollnumber(image_path, labels):
    # Your full find_rollnumber logic here...
    print("Simulating find_rollnumber...")
    return "123456789" # Placeholder return

def chq(detected_list, correct_answers):
    # Your full chq logic for comparing answers...
    print("Simulating chq...")
    total_marks = f"{len(correct_answers) - 5} / {len(correct_answers)}"
    wrong_answers = "Question 5, Question 10" # Placeholder
    return total_marks, wrong_answers

def feed_record(roll_number, marks):
    # Your full feed_record logic to save to Excel...
    print(f"Simulating feed_record for Roll {roll_number} with marks {marks}")
    pass # Placeholder

# --- 3. AI-POWERED ANSWER KEY GENERATOR ---
def generate_answer_key_from_image(question_paper_path):
    """Uses Gemini Vision to solve questions from an image of a question paper."""
    print("🤖 Solving question paper using LLM...")
    try:
        question_paper_image = PIL.Image.open(question_paper_path)
        prompt = """
        You are an expert AI with deep knowledge in Physics, Chemistry, and Biology, specializing in the NEET exam syllabus. 
        Analyze the provided image of a multiple-choice question paper. For each question, determine the single correct option.
        Your final output MUST be a single, continuous string of characters representing the correct options in order. 
        Do not include question numbers, spaces, or explanations. Example Output: ACBDDABCCADDB...
        """
        response = vision_model.generate_content([prompt, question_paper_image])
        answer_string = response.text.strip().replace(" ", "").replace("\n", "")
        print(f"   - LLM-generated answer key: {answer_string}")
        return answer_string
    except Exception as e:
        print(f"   - Error during LLM answer generation: {e}")
        return None

# --- 4. FLASK ROUTES ---

# --- User Management Routes ---
@app.route('/')
def home():
    return render_template('login_page.html') # Assuming you have this template

@app.route('/login', methods=['POST'])
def login():
    # Your login logic...
    session['email'] = request.form['email'] # Simplified for example
    return redirect(url_for('dashboard'))

@app.route('/register', methods=['POST'])
def register():
    # Your registration logic...
    flash("Registration successful!")
    return redirect(url_for('home'))

@app.route('/dashboard')
def dashboard():
    if 'email' in session:
        return render_template('dashboard.html') # Create a dashboard template with links
    return redirect(url_for('home'))

@app.route('/logout')
def logout():
    session.pop('email', None)
    return redirect(url_for('home'))

# --- OMR Evaluator Routes ---
@app.route('/upload_omr', methods=['GET', 'POST'])
def upload_and_evaluate_omr():
    global total_marks, wrong_answers, roll_num
    if 'email' not in session: return redirect(url_for('home'))
    
    if request.method == 'POST':
        student_sheet_file = request.files.get('student_sheet')
        question_paper_file = request.files.get('question_paper')

        if not student_sheet_file or not question_paper_file:
            flash("Please upload both the student's OMR sheet and the question paper.")
            return redirect(request.url)

        student_filepath = os.path.join(app.config['UPLOAD_FOLDER'], "student_omr.png")
        paper_filepath = os.path.join(app.config['UPLOAD_FOLDER'], "question_paper.png")
        student_sheet_file.save(student_filepath)
        question_paper_file.save(paper_filepath)

        # Step A: Process Student's OMR
        labels = get_label(student_filepath, yolo_model)
        roll_num = find_rollnumber(student_filepath, labels)
        student_answers = final_answers(student_filepath, labels)

        # Step B: Generate Correct Answers with LLM
        correct_answers = generate_answer_key_from_image(paper_filepath)
        
        if not correct_answers:
            flash("Could not generate an answer key from the question paper. Please try a clearer image.")
            return redirect(request.url)

        # Step C: Compare and Get Results
        total_marks, wrong_answers = chq(student_answers, correct_answers)
        
        return redirect(url_for('display', eval_ans=student_answers, eval_roll=roll_num))

    return render_template('upload.html')

@app.route('/display')
def display():
    # Your logic to display the processed OMR results...
    return render_template('display.html', images=[], eval_ans=[], eval_roll=roll_num)

@app.route('/final_evaluation', methods=['POST'])
def final_evaluation():
    # Your logic to save the final record...
    feed_record(roll_num, total_marks)
    return render_template('result.html', total_marks=total_marks, wrong_answer=wrong_answers)

# --- College Predictor Routes ---
@app.route('/train-model')
def train_model_route():
    if 'email' not in session: return redirect(url_for('home'))
    try:
        train_admission_model()
        flash("Model training complete! The predictor is ready.", "success")
    except Exception as e:
        flash(f"An error occurred during training: {e}", "danger")
    return redirect(url_for('dashboard'))

@app.route('/predictor', methods=['GET'])
def predictor_page():
    if 'email' not in session: return redirect(url_for('home'))
    try:
        with open('college_predictor/neet_cutoffs_dataset.json', 'r') as f:
            data = json.load(f)
        college_names = sorted(list(set(item['college_name'] for item in data)))
    except Exception:
        college_names = []
        flash("College dataset not found. Please run the scrapers first.", "warning")
    return render_template('predictor.html', colleges=college_names)

@app.route('/get_prediction', methods=['POST'])
def get_prediction():
    if 'email' not in session: return redirect(url_for('home'))
    try:
        user_marks = int(request.form['marks'])
        user_caste = request.form['caste']
        user_domicile = request.form['domicile']
        college_name = request.form['college_name']
        
        # A simple lookup for college type. A real app might need a better method.
        with open('college_predictor/neet_cutoffs_dataset.json', 'r') as f:
            data = json.load(f)
        college_info = next((item for item in data if item['college_name'] == college_name), None)
        college_type = college_info.get('type', 'Govt') if college_info else 'Govt'
        
        prediction = predict_admission_probability(
            user_marks, college_name, college_type, user_caste, user_domicile
        )
        
        college_names = sorted(list(set(item['college_name'] for item in data)))
        return render_template('predictor.html', colleges=college_names, prediction=prediction, last_input=request.form)
    
    except Exception as e:
        flash(f"An error occurred during prediction: {e}", "danger")
        return redirect(url_for('predictor_page'))

# --- 5. APP RUNNER ---
if __name__ == "__main__":
    app.run(debug=True)