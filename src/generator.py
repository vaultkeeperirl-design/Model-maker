import random
import yaml
import os

def get_random_gene(gene_pool):
    """Returns a random model ID from the gene pool."""
    return random.choice(gene_pool)

def generate_slerp_config(gene_pool):
    """Generates a SLERP merge configuration."""
    model_a = get_random_gene(gene_pool)
    model_b = get_random_gene(gene_pool)
    while model_b == model_a and len(gene_pool) > 1:
        model_b = get_random_gene(gene_pool)

    t = round(random.uniform(0.1, 0.9), 2)
    config = {
        'models': [
            {'model': model_a, 'parameters': {'weight': 1.0 - t}},
            {'model': model_b, 'parameters': {'weight': t}}
        ],
        'merge_method': 'slerp',
        'base_model': model_a,
        'parameters': {
            't': [{'filter': 'self_attn', 'value': [round(random.uniform(0, 1), 2) for _ in range(4)]},
                  {'filter': 'mlp', 'value': [round(random.uniform(0, 1), 2) for _ in range(4)]},
                  {'value': t}],
        },
        'dtype': 'float16',
    }
    return config

def generate_ties_config(gene_pool):
    """Generates a TIES merge configuration."""
    base_model = get_random_gene(gene_pool)
    num_models = random.randint(2, min(4, len(gene_pool)))
    models = [{'model': base_model}]

    selected = [base_model]
    for _ in range(num_models - 1):
        model = get_random_gene(gene_pool)
        if model not in selected:
            weight = round(random.uniform(0.1, 0.9), 2)
            density = round(random.uniform(0.1, 0.9), 2)
            models.append({'model': model, 'parameters': {'density': density, 'weight': weight}})
            selected.append(model)

    config = {
        'models': models,
        'merge_method': 'ties',
        'base_model': base_model,
        'parameters': {
            'normalize': random.choice([True, False]),
            'int8_mask': random.choice([True, False])
        },
        'dtype': 'float16',
    }
    return config

def generate_passthrough_config(gene_pool):
    """Generates a passthrough (frankenmerge) configuration."""
    base_model = get_random_gene(gene_pool)

    # We guess the number of layers, commonly 32 for 7B models
    num_layers = 32

    slices = []
    current_layer = 0
    while current_layer < num_layers:
        model = get_random_gene(gene_pool)
        chunk_size = random.randint(4, 16)
        end_layer = min(current_layer + chunk_size, num_layers)

        # Sometimes overlap layers (the secret sauce!)
        overlap = random.randint(0, 2) if current_layer > 0 else 0

        slices.append({
            'sources': [
                {'model': model, 'layer_range': [current_layer - overlap, end_layer]}
            ]
        })
        current_layer = end_layer

    config = {
        'slices': slices,
        'merge_method': 'passthrough',
        'dtype': 'float16',
    }
    return config

def generate_moe_config(gene_pool):
    """Generates a Mixture of Experts configuration."""
    base_model = get_random_gene(gene_pool)
    num_experts = random.choice([2, 4, 8])

    experts = []
    selected = set()
    for _ in range(num_experts):
        model = get_random_gene(gene_pool)
        experts.append({'source_model': model, 'positive_prompts': [f"Expert for {random.choice(['coding', 'math', 'logic', 'reasoning', 'chat', 'writing', 'science'])}"]})
        selected.add(model)

    config = {
        'base_model': base_model,
        'experts': experts,
        'gate_mode': random.choice(['hidden', 'cheap_embed']),
        'dtype': 'float16',
    }
    return config

def generate_random_config(gene_pool, output_path):
    """Generates a random merge configuration and saves it to YAML."""
    methods = ['slerp', 'ties', 'passthrough', 'moe']
    # Moe has a specific tool in mergekit usually, but we represent it in yaml
    method = random.choice(methods)

    if method == 'slerp':
        config = generate_slerp_config(gene_pool)
    elif method == 'ties':
        config = generate_ties_config(gene_pool)
    elif method == 'passthrough':
        config = generate_passthrough_config(gene_pool)
    elif method == 'moe':
        config = generate_moe_config(gene_pool)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(config, f, sort_keys=False)

    return method, config
