// Baseline smoke check only: upstream BF16 GPT-2, no checkpoint scheduler yet.
#define TESTING
#include "llm.c/train_gpt2.cu"
#include <vector>

int main() {
    multi_gpu_config = multi_gpu_config_init(-1, -1, -1, "", "", "mpi");
    common_start(false, true);
    GPT2 model;
    gpt2_init_common(&model);
    gpt_build_from_descriptor(&model, "d12");
    model.recompute = 0;
    const int B = 1, T = 128;
    gpt2_allocate_state(&model, B, T);
    std::vector<int> inputs(B * T), targets(B * T);
    for (int i = 0; i < B * T; ++i) {
        inputs[i] = i % model.config.vocab_size;
        targets[i] = (i + 1) % model.config.vocab_size;
    }
    gpt2_forward(&model, inputs.data(), B, T);
    gpt2_backward_and_reduce(&model, inputs.data(), targets.data(), 1, 0);
    if (!std::isfinite(model.mean_loss)) {
        fprintf(stderr, "FAIL: nonfinite loss\n");
        return 1;
    }
    std::vector<floatX> gradients(model.num_parameters);
    cudaCheck(cudaMemcpy(gradients.data(), model.grads_memory,
                         model.num_parameters * sizeof(floatX), cudaMemcpyDeviceToHost));
    size_t nonzero = 0;
    for (size_t i = 0; i < gradients.size(); ++i) {
        const float value = (float)gradients[i];
        if (!std::isfinite(value)) {
            fprintf(stderr, "FAIL: nonfinite gradient at %zu\n", i);
            return 1;
        }
        nonzero += value != 0.0f;
    }
    if (nonzero == 0) {
        fprintf(stderr, "FAIL: all gradients are zero\n");
        return 1;
    }
    printf("PASS: CUDA BF16 GPT-2 forward/backward, B=1 T=128, loss=%.6f, "
           "%zu finite gradient elements, %zu nonzero\n",
           model.mean_loss, gradients.size(), nonzero);
    gpt2_free(&model);
    common_free(model);
    return 0;
}
