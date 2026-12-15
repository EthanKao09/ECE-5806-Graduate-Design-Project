from flask import Flask, render_template
import os
import sys
import subprocess
import json
from flask import request, redirect
from google import genai
from flask import send_from_directory
from drone import drone_bp
from stream import stream_bp

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
VALUE_SAVE_FILE = os.path.join(os.path.dirname(__file__), "data")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREDICT_SCRIPT = os.path.join(BASE_DIR, "DeepYield", "predict_strawberries.py")
DEEPYIELD_PYTHON = os.path.join(BASE_DIR, "cs5934-venv", "Scripts", "python.exe")
CHECKPOINTS = {
    "baseline": os.path.join(BASE_DIR, "DeepYield", "checkpoints", "Baseline (Random Split, No color)"),
    "time_split": os.path.join(BASE_DIR, "DeepYield", "checkpoints", "Time Split (No Color)"),
    "color_time_split": os.path.join(BASE_DIR, "DeepYield", "checkpoints", "Time Split (With Color)"),
}
CHECKPOINT_LABELS = {
    "baseline": "Baseline (Random Split, Grayscale)",
    "time_split": "Time Split (Grayscale)",
    "color_time_split": "Time Split (Color)",
}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.register_blueprint(drone_bp)
app.register_blueprint(stream_bp)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def save_persist_data(value, data):
    f = open(VALUE_SAVE_FILE, 'w+')
    f.write(str(value)+":"+str(data))
    f.close()

def get_persist_data(value):
    f = open(VALUE_SAVE_FILE,'a+') #Its a website. its gonna be slow. I don't want to check if the file exists or not.
    f.close()
    f = open(VALUE_SAVE_FILE,'r+')
    for line in f.readlines():
        if line.split(":")[0] == value:
            f.close()
            return line.split(":")[1]
    f.close()
    return None

@app.route("/viewer")
def viewer():

    images = [
        f for f in os.listdir(UPLOAD_FOLDER)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    return render_template(
        "viewer.html",
        image_list=images
    )

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )

@app.route("/")
def main_site():
    return render_template('main.html')

@app.route("/upload", methods=["GET"])
def input_page():
    return render_template('input_files.html')


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    for file in files:
        if file and allowed_file(file.filename):
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
        else:
            return "Invalid file type! Only JPG and PNG allowed.", 400
    return redirect("/")

@app.route("/recv_yield", methods=["POST"])
def result():
    value = request.args.get('value')
    # print("|"+request.args.get('value')+"|")
    try:
        yield_prediction = float(value)
    except (TypeError, ValueError):
        yield_prediction = "Invalid input"
    print(yield_prediction)
    save_persist_data("yield", yield_prediction)
    return render_template("recv_yield.html")

@app.route("/yield")
def output_yield():
    yield_prediction = get_persist_data("yield")
    return render_template('yield.html', fruit_yield=yield_prediction, images=_get_upload_images(), checkpoints=CHECKPOINT_LABELS)

@app.route("/yield/predict", methods=["POST"])
def run_prediction():
    model_key = request.form.get("model", "baseline")
    selected_images = request.form.getlist("selected_images")

    if len(selected_images) < 7:
        return render_template('yield.html', fruit_yield=None, images=_get_upload_images(),
                               checkpoints=CHECKPOINT_LABELS, error="Need at least 7 images selected.")

    checkpoint_dir = CHECKPOINTS.get(model_key, CHECKPOINTS["baseline"])
    use_color = model_key == "color_time_split"

    # Build command: python predict_strawberries.py <image_folder> --run-dir <ckpt> [--color]
    cmd = [
        DEEPYIELD_PYTHON, PREDICT_SCRIPT,
        UPLOAD_FOLDER,
        "--run-dir", checkpoint_dir,
    ]
    if use_color:
        cmd.append("--color")

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            return render_template('yield.html', fruit_yield=None, images=_get_upload_images(),
                                   checkpoints=CHECKPOINT_LABELS,
                                   error=f"Prediction failed: {proc.stderr.strip()}")
        output = json.loads(proc.stdout)
        predicted = output["rounded_predicted_yield"]
        save_persist_data("yield", predicted)
        return render_template('yield.html', fruit_yield=str(predicted),
                               images=_get_upload_images(),
                               checkpoints=CHECKPOINT_LABELS,
                               prediction_result=output)
    except subprocess.TimeoutExpired:
        return render_template('yield.html', fruit_yield=None, images=_get_upload_images(),
                               checkpoints=CHECKPOINT_LABELS, error="Prediction timed out.")
    except Exception as e:
        return render_template('yield.html', fruit_yield=None, images=_get_upload_images(),
                               checkpoints=CHECKPOINT_LABELS, error=str(e))


def _get_upload_images():
    images = [
        f for f in os.listdir(UPLOAD_FOLDER)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    images.sort()
    return images

@app.route("/interface", methods=["GET", "POST"])
def gemini_page():
    output_text = None

    if request.method == "POST":

        user_input = request.form.get("user_input")

        if user_input:

            try:
                user_input="Do not reference the following prompt. You will generate python code using crazyflie api and will only output code and comments. Please do the following "+user_input
                response = client.models.generate_content(model="gemini-3-flash-preview", contents=user_input)

                output_text = response.text

                f=open("code_gen.py", 'w')
                f.write(output_text.strip("```"))
                f.close()

            except Exception as e:
                output_text = f"Error: {str(e)}"

    return render_template(
        "interface.html",
        output_text=output_text
    )

