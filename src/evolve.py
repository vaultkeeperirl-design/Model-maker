import argparse
import os
import shutil
import uuid
import json
import logging
from .generator import generate_random_config
from .merger import merge_model
from .evaluator import evaluate_model

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Automated Evolutionary Model Merging Pipeline")
    parser.add_argument("--gene_pool", nargs="+", required=True, help="List of Hugging Face repository IDs to use as the initial gene pool.")
    parser.add_argument("--generations", type=int, default=10, help="Number of evolutionary generations to run.")
    parser.add_argument("--population_size", type=int, default=5, help="Number of models to generate per generation.")
    parser.add_argument("--workspace", type=str, default="./workspace", help="Directory to store merged models and configs.")
    parser.add_argument("--keep_top_k", type=int, default=2, help="Number of best models to keep per generation (others are deleted to save space).")
    parser.add_argument("--limit_evals", type=int, default=None, help="Limit the number of evaluation examples (useful for testing).")
    args = parser.parse_args()

    # Initial setup
    os.makedirs(args.workspace, exist_ok=True)
    best_models = [] # List of tuples: (model_path, fitness, method)

    logging.info(f"Starting evolutionary pipeline with gene pool: {args.gene_pool}")
    logging.info(f"Workspace: {args.workspace}")

    for generation in range(1, args.generations + 1):
        logging.info(f"\n{'='*20} Generation {generation} {'='*20}")
        current_generation_models = []

        for i in range(args.population_size):
            logging.info(f"\n--- Model {i+1}/{args.population_size} ---")

            # Generate a unique ID for this model
            model_id = str(uuid.uuid4())[:8]
            output_dir = os.path.join(args.workspace, f"gen{generation}_model_{model_id}")
            config_path = os.path.join(args.workspace, f"gen{generation}_config_{model_id}.yml")

            # 1. Generate Configuration
            # If we have best models from previous generations, mix them into the gene pool!
            current_gene_pool = args.gene_pool.copy()
            if best_models:
                 current_gene_pool.extend([m[0] for m in best_models])
                 logging.info(f"Updated gene pool with top models from previous generations.")

            try:
                 method, config = generate_random_config(current_gene_pool, config_path)
                 logging.info(f"Generated {method} configuration at {config_path}")
            except Exception as e:
                 logging.error(f"Failed to generate configuration: {e}")
                 continue

            # 2. Merge Model
            logging.info(f"Merging model...")
            success, _ = merge_model(config_path, output_dir, method)

            if not success:
                logging.warning(f"Merge failed for {model_id}, skipping evaluation.")
                continue

            # 3. Evaluate Model
            logging.info(f"Evaluating model...")
            fitness, scores = evaluate_model(output_dir, limit=args.limit_evals)

            if fitness > 0:
                logging.info(f"Model {model_id} evaluated successfully. Fitness: {fitness:.4f}")
                current_generation_models.append((output_dir, fitness, method, scores, config_path))
            else:
                logging.warning(f"Evaluation failed or returned 0 for {model_id}.")
                # Cleanup failed eval model to save space
                shutil.rmtree(output_dir, ignore_errors=True)
                os.remove(config_path)

        # 4. Selection (Keep top K)
        logging.info(f"\n--- Generation {generation} Results ---")
        if not current_generation_models:
             logging.warning("No models successfully merged and evaluated this generation.")
             continue

        # Sort current generation by fitness descending
        current_generation_models.sort(key=lambda x: x[1], reverse=True)

        # Combine with previous best, sort again, and keep top K overall
        all_models = current_generation_models + best_models
        all_models.sort(key=lambda x: x[1], reverse=True)
        best_models = all_models[:args.keep_top_k]

        logging.info("Top models so far:")
        for idx, m in enumerate(best_models):
             logging.info(f"  {idx+1}. {m[0]} (Method: {m[2]}, Fitness: {m[1]:.4f})")

        # Cleanup models not in the top K
        logging.info("Cleaning up underperforming models...")
        for m in all_models[args.keep_top_k:]:
             model_path = m[0]
             if os.path.exists(model_path):
                 logging.info(f"Deleting {model_path} to save space.")
                 shutil.rmtree(model_path, ignore_errors=True)
                 # Optionally delete the config too
                 if len(m) > 4:
                     config_path = m[4]
                     if os.path.exists(config_path):
                         os.remove(config_path)

    logging.info(f"\n{'='*20} Pipeline Complete {'='*20}")
    logging.info("Final Top Models:")
    for idx, m in enumerate(best_models):
         logging.info(f"  {idx+1}. {m[0]} (Method: {m[2]}, Fitness: {m[1]:.4f}, Scores: {m[3] if len(m) > 3 else 'N/A'})")

if __name__ == "__main__":
    main()
