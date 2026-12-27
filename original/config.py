"""Default configuration for the original (ICNP 2025) Gungnir pipeline.

All paths are relative to the repository directory `original/`; run scripts from
that directory or pass explicit CLI paths.
"""

config = dict(
    # Model parameters
    start_token_id=6,
    hidden_size=128,
    num_heads=8,
    num_layers=6,
    input_length=5,
    num_models=1,

    # Input data and vocabulary
    seed_file="data/FRPseed/ICMPv6.txt",
    population_csv="data/Population_Gungnir_sample.csv",
    vocabulary_path="vocab_Gungnir.csv",
    routing_prefix_file="data/routingprefix.txt",

    # Generation and output
    generations_per_context=50,
    target_type="ICMPv6",
    target_csv="Prediction/Target_ICMPv6.csv",
    output_file="Prediction/generated_ICMPv6.txt",

    # BGP database, lookup table, and model checkpoint
    bgp_database="data/latestv6.dat",
    lookup_table="data/as_org_category.csv",
    model_path="model/Gungnir",
)
