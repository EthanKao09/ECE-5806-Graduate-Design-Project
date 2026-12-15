import os
import subprocess

from flask import Blueprint, render_template, request
from google import genai

drone_bp = Blueprint('drone', __name__)

DRONE_SYSTEM_PROMPT = """You are a drone flight code generator. You ONLY output valid Python code for controlling a Crazyflie 2.1+ drone.

Rules:
- Use cflib (cflib.crtp, cflib.crazyflie, cflib.crazyflie.syncCrazyflie, cflib.positioning.motion_commander)
- Always use URI = 'radio://0/80/2M/E7E7E7E7E7'
- Always call cflib.crtp.init_drivers() before connecting
- Use SyncCrazyflie and MotionCommander context managers
- Default hover height: 0.5m
- Default velocity: 0.2 m/s
- Max movement in any direction: 2.0m for safety
- Max flight time: 60 seconds for safety
- Output ONLY the Python code, no markdown fences, no explanations
- The code must be a complete runnable script
- Always include proper takeoff and landing (MotionCommander handles this automatically via context manager)
"""

FLIGHT_DIR = os.path.join(os.path.dirname(__file__), '..', 'flight')


@drone_bp.route("/drone")
def drone_page():
    return render_template("drone.html")


@drone_bp.route("/drone/generate", methods=["POST"])
def drone_generate():
    api_key = request.form.get("api_key", "").strip()
    user_prompt = request.form.get("user_prompt", "").strip()

    if not api_key or not user_prompt:
        return render_template("drone.html", error="API key and prompt are required.")

    try:
        drone_client = genai.Client(api_key=api_key)
        response = drone_client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=DRONE_SYSTEM_PROMPT + "\n\nUser request: " + user_prompt
        )
        code = response.text.strip()
        # Strip markdown code fences if present
        if code.startswith("```"):
            lines = code.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            code = "\n".join(lines)

        return render_template("drone.html", generated_code=code, api_key=api_key, user_prompt=user_prompt)
    except Exception as e:
        return render_template("drone.html", error=f"LLM Error: {str(e)}", api_key=api_key, user_prompt=user_prompt)


@drone_bp.route("/drone/run", methods=["POST"])
def drone_run():
    code = request.form.get("code", "")
    if not code:
        return render_template("drone.html", error="No code to run.")

    script_path = os.path.join(FLIGHT_DIR, "drone_control_generated.py")
    with open(script_path, 'w') as f:
        f.write(code)

    try:
        result = subprocess.run(
            ["python3", script_path],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=FLIGHT_DIR
        )
        output = result.stdout
        if result.stderr:
            output += "\n--- STDERR ---\n" + result.stderr
        run_success = result.returncode == 0
    except subprocess.TimeoutExpired:
        output = "Script timed out after 120 seconds."
        run_success = False
    except Exception as e:
        output = f"Execution error: {str(e)}"
        run_success = False

    return render_template("drone.html", generated_code=code, run_output=output, run_success=run_success)
