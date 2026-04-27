import subprocess
import sys
import os

def run_script(script_name):
    print(f"Running {script_name}...")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, script_name], capture_output=True, text=True, env=env)
    if result.returncode != 0:
        print(f"Error running {script_name}:\n{result.stderr}")
    else:
        print(result.stdout)

def main():
    scripts = [
        "src/training/train_tpi.py",
        "src/training/train_rpi.py",
        "src/training/train_high_dim.py",
        "experiments/run_backtest.py",
        "experiments/reproduce_tables.py",
        "experiments/plots.py"
    ]
    
    for script in scripts:
        run_script(script)
        
    print("All tasks completed. Check outputs/tables and outputs/figures for results.")

if __name__ == "__main__":
    main()
