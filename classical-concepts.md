# LLM engine ideas and their classic versions

| LLM engine | Classic version |
|---|---|
| Paged KV cache, block tables | Virtual memory, page tables |
| Prefix caching with reference counts | Content-addressed cache with shared pages |
| Evicting cache blocks | Page replacement (LRU) |
| Preemption by swap or recompute | Swapping to disk, or dropping and refetching |
| Continuous batching | Preemptive scheduling at a fixed time slice |
| Chunked prefill | Capping each job's quantum, so one long job doesn't starve the rest |
| Roofline | The same compute-versus-memory-bandwidth analysis used on CPUs |
