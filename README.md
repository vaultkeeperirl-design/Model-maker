# Automated Model Evolutionary Pipeline

This repository contains an automated pipeline designed to mathematically combine ("frankenmerge") language models using evolutionary strategies. It uses `mergekit` to generate and execute novel merge configurations and evaluates the results using `lm-evaluation-harness` to find the highest-performing combinations.

## Features

-   **Automated Configuration Generation:** Randomly generates `mergekit` YAML configurations for various merge methods (SLERP, TIES, Passthrough/Frankenmerge, and Mixture of Experts) from a provided "gene pool" of base models.
-   **Evolutionary Loop:** Iteratively generates, merges, and evaluates models over multiple generations.
-   **Automated Evaluation:** Integrates `lm-evaluation-harness` to score models on benchmarks like MMLU and GSM8K to calculate a "fitness" score.
-   **Disk Space Management:** Automatically deletes underperforming models to save valuable disk space during the intensive merging process.
-   **Self-Improving:** The highest-scoring models from previous generations are mixed back into the gene pool, allowing the pipeline to incrementally build upon its successes.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Install Dependencies:**
    It is highly recommended to use a virtual environment.
    ```bash
    pip install -r requirements.txt
    ```
    *Note: `mergekit` and `lm-eval` may require specific PyTorch builds depending on your hardware (CUDA/ROCm). Ensure your environment is correctly configured for GPU acceleration.*

## Usage

Run the pipeline using the `run_pipeline.py` script. You must provide an initial pool of Hugging Face model IDs.

```bash
python run_pipeline.py --gene_pool meta-llama/Meta-Llama-3-8B mistralai/Mistral-7B-v0.1 --generations 5 --population_size 3
```

### Arguments

-   `--gene_pool`: (Required) A space-separated list of Hugging Face repository IDs to use as the starting models. (e.g., `meta-llama/Meta-Llama-3-8B mistralai/Mistral-7B-Instruct-v0.2`)
-   `--generations`: (Optional) The number of evolutionary cycles to run. Default is 10.
-   `--population_size`: (Optional) The number of merge configurations to generate and test *per generation*. Default is 5.
-   `--workspace`: (Optional) The directory where intermediate models, configurations, and logs will be saved. Default is `./workspace`.
-   `--keep_top_k`: (Optional) The number of top-performing models to keep. Models ranking below this are deleted to save disk space. Default is 2.
-   `--limit_evals`: (Optional) Limits the number of evaluation examples run by `lm-eval`. Very useful for rapid testing and debugging the pipeline before running full benchmarks. Default is `None` (run full evaluations).

## How it Works

1.  **Generation:** The `generator.py` script randomly selects models from the gene pool and constructs a `mergekit` YAML configuration. It randomly selects between SLERP, TIES, Passthrough (layer stacking), and MoE methods, randomizing parameters like weights, densities, and layer ranges ("the secret sauce").
2.  **Merging:** The `merger.py` script executes the `mergekit` CLI using the generated configuration.
3.  **Evaluation:** If the merge is successful, `evaluator.py` runs `lm-evaluation-harness` (defaulting to MMLU and GSM8K). The average score across these tasks becomes the model's fitness.
4.  **Selection:** The `evolve.py` orchestration script sorts the generated models by their fitness score. The best models are kept, and their paths are added back into the `gene_pool` for the next generation. Underperforming models are deleted.

## Disclaimer

Running this pipeline requires significant computational resources:
-   **Disk Space:** Model weights are large. Ensure you have ample storage (hundreds of GBs or TBs) even with the automated cleanup.
-   **RAM/VRAM:** Merging models, especially creating MoEs or merging large parameter models, requires substantial system RAM and potentially GPU VRAM depending on the merge method and parameters.
-   **Compute:** Evaluating models on MMLU/GSM8K is compute-intensive and requires a capable GPU.
