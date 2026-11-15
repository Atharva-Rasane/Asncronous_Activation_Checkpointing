What their Paper does:

Parallelized Reversible Backpropagation algorithm that parallelizes the additional activation re-computation overhead in reversible training with the gradient computation itself in backpropagation phase.

# Atharva's Comments
Points I Thought were intresting
- Vision Transformers Might be a good canidate for experimenetation and usecase as they have a high activation memory usage


Challenges they faced thats relavent to our peoject
1. Standard autodifferentation frameworks like PyTorch use a CUDA stream by default to maintain sequential ordering for GPU operations.
2.  PyTorch is unable to free memory efficiently in parallel processes as there is no asynchronous implementation of CUDA free yet. Thus, it requires a costly CUDA free operation which synchronizes our streams and thus slows our process down significantly


We were mainly intrested in this as a starting point for our implemnetation

Their Repo: https://github.com/karttikeya/minREV