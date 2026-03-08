import subprocess
import json
import os

def evaluate_model(model_path, tasks=["mmlu", "gsm8k"], num_fewshot=5, limit=None):
    """
    Evaluates the model on given tasks using lm-evaluation-harness.
    """
    print(f"Evaluating model at {model_path} on tasks: {tasks}...")

    # Base command for lm_eval
    cmd = [
        "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_path},dtype=float16",
        "--tasks", ",".join(tasks),
        "--num_fewshot", str(num_fewshot),
        "--batch_size", "auto",
        "--output_path", os.path.join(model_path, "eval_results.json")
    ]

    # Add limit for faster testing if needed
    if limit:
        cmd.extend(["--limit", str(limit)])

    try:
        # Run lm_eval
        # Capture output, but also print it for debugging if needed
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("Evaluation completed.")

        # Read the resulting JSON
        with open(os.path.join(model_path, "eval_results.json"), 'r') as f:
            results_data = json.load(f)

        scores = {}
        for task in tasks:
            if task in results_data['results']:
                # MMLU typically uses acc, GSM8K uses exact_match
                if 'acc,none' in results_data['results'][task]:
                    scores[task] = results_data['results'][task]['acc,none']
                elif 'exact_match,strict-match' in results_data['results'][task]:
                    scores[task] = results_data['results'][task]['exact_match,strict-match']
                elif 'acc_norm,none' in results_data['results'][task]:
                    scores[task] = results_data['results'][task]['acc_norm,none']
                else:
                    # Fallback
                    scores[task] = list(results_data['results'][task].values())[0]
            else:
                scores[task] = 0.0

        # Calculate fitness
        fitness = sum(scores.values()) / len(scores) if scores else 0.0

        print(f"Model {model_path} scores: {scores}, Fitness: {fitness}")
        return fitness, scores

    except subprocess.CalledProcessError as e:
        print(f"Evaluation failed with error: {e.stderr}")
        return 0.0, {}
    except FileNotFoundError:
        print(f"lm_eval not found, or results file not created.")
        return 0.0, {}
    except Exception as e:
        print(f"Unexpected error during evaluation: {e}")
        return 0.0, {}
