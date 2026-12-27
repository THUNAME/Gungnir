"""Default configuration for the original (ICNP 2025) Gungnir pipeline.

All paths are relative to the repository directory `original/`; run scripts from
that directory or pass explicit CLI paths.
"""

config = dict(
    # define model parameters
    start_token_id=6,

    hidden_size=128,
    num_heads=8,
    num_layers=6,
    input_length=5,

    # seedfile contains the known FRP prefixes used to filter generated results
    seedfile="data/FRPseed/ICMPv6.txt",

    # Population CSV used to build the 260-entry context/bit vocabulary
    dataset="data/Population_Gungnir_sample.csv",

    vocab_save_path="vocab_Gungnir.csv",

    # Optional TSV input for make_Prediction.py: "<ipv6/cidr>\t<asn>" per line
    routingprefix_file="data/routingprefix.txt",
    num_genarate_FRP=50,
    num_models=1,

    # pyasn BGP database and AS/organization lookup table
    pyasnfile="data/latestv6.dat",
    lookuptablefile="data/as_org_category.csv",

    # model path without the .pth suffix
    model_path="model/Gungnir",

    # target CSV consumed by Strategy.py (six or seven columns)
    Prediction_path="Prediction/Target_ICMPv6.csv",

    # output file appended by Strategy.py
    genarate_FRP_path="Prediction/PredictionFRP_ICMPv6.txt",
)
