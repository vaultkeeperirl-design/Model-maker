import os
import subprocess
import shutil

def merge_model(config_path, output_dir, method):
    """
    Executes mergekit using the provided YAML configuration.
    Handles different mergekit commands depending on the method.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting merge of type '{method}' using config {config_path}...")

    # Run the appropriate mergekit command
    if method == 'moe':
        cmd = [
            "mergekit-moe",
            config_path,
            output_dir,
            "--copy-tokenizer"
        ]
    else:
        cmd = [
            "mergekit-yaml",
            config_path,
            output_dir,
            "--copy-tokenizer",
            "--lazy-unpickle",
            "--allow-crimes",
            "--out-shard-size", "1B"
        ]

    try:
        # Run mergekit
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"Merge completed successfully. Output saved to {output_dir}")
        return True, result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Merge failed with error: {e.stderr}")
        # Clean up failed directory
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        return False, e.stderr
