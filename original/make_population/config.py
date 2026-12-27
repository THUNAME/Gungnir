"""Configuration for Population data generation in the original pipeline."""

config = dict(
    bgp_database="data/latestv6.dat",
    seed_dir="data/FRPseed/",
    lookup_table="data/as_org_category.csv",
    output_csv="data/Population_Gungnir_generated.csv",
)
