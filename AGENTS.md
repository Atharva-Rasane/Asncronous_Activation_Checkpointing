# Delta allocation protection

Never cancel, delete, release, or otherwise terminate a Delta Slurm allocation under any circumstances. This applies to pending and running jobs. Never send `scancel` to an allocation job ID, signal its holding process, or use account-wide cancellation or cleanup commands.

To stop an experiment, use its stop helper or stop only its own Slurm job step. Preserve the allocation through its scheduled expiration.

Never cancel, delete, or remove any other job without explicit confirmation from the user for that specific job.

# Parallel work

Spawn agents for independent implementation, investigation, or validation work when it can run in parallel. Give each agent a clear scope and verify the combined result before reporting completion.

# Delta memory experiments

Run short memory and throughput trials before full training. Present the measured choices to the user and ask which configuration to run. Wait for explicit approval of a specific measured configuration before starting either full-length training run. Keep the Delta allocation in place while waiting.
