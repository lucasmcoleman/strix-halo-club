# stack — on-demand serving layer

`llama-swap.yaml` maps validated recipes into llama-swap (one model at a time,
TTL-based unload). Migration path per recipe:

1. Recipe reaches **verified** → its production compose file gets a comment
   pointing at the recipe dir.
2. Recipe reaches **benchmarked** + stable in daily use → swap the production
   llama-swap entry to this file's entry (mind the port change, e.g. 4006→4810).
3. All entries migrated → this file replaces the pre-existing production llama-swap config.

Until step 3, do NOT run a second llama-swap instance against the same GPU —
two on-demand managers with one memory pool = OOM roulette.
