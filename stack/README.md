# stack: on-demand serving layer

`llama-swap.yaml` maps validated recipes into llama-swap (one model at a time,
TTL-based unload). Migration path per recipe:

1. Recipe reaches **verified**, then its production compose file gets a comment
   pointing at the recipe dir.
2. Recipe reaches **benchmarked** and is stable in daily use, then swap the
   production llama-swap entry to this file's entry (mind the port change,
   e.g. 4006 to 4810).
3. All entries migrated, then this file replaces the pre-existing production
   llama-swap config.

Until step 3, do NOT run a second llama-swap instance against the same GPU:
running two on-demand managers against one shared memory pool will
over-allocate and OOM the machine.
