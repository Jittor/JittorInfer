#include "forch/forch.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/gelu.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/layer_norm.hpp"
#include "forch/ops/mat_mul.hpp"

#include "forch/backend/forch-ge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <random>
#include <vector>

using namespace forch;

// Helper to create randomized buffer
std::vector<float> create_random_buffer(int size, float range = 0.1f) {
  std::vector<float>                    buffer(size);
  std::default_random_engine            generator(42); // Fixed seed
  std::uniform_real_distribution<float> distribution(-range, range);
  for (int i = 0; i < size; ++i) {
    buffer[i] = distribution(generator);
  }
  return buffer;
}

// Vision Transformer MLP with GELU
struct VisionMLP {
  int                hidden_size;
  int                intermediate_size;
  std::vector<float> fc1_weight_data;
  std::vector<float> fc1_bias_data;
  std::vector<float> fc2_weight_data;
  std::vector<float> fc2_bias_data;
  Tensor             fc1_weight;
  Tensor             fc1_bias;
  Tensor             fc2_weight;
  Tensor             fc2_bias;

  VisionMLP(int hidden_size, int intermediate_size)
      : hidden_size(hidden_size), intermediate_size(intermediate_size),
        fc1_weight_data(create_random_buffer(intermediate_size * hidden_size)),
        fc1_bias_data(create_random_buffer(intermediate_size)),
        fc2_weight_data(create_random_buffer(hidden_size * intermediate_size)),
        fc2_bias_data(create_random_buffer(hidden_size)),
        fc1_weight(
          op::load_from_buffer(reinterpret_cast<Buffer>(fc1_weight_data.data()),
            {intermediate_size, hidden_size}, DType::FP32)
            .set_name("mlp.fc1.weight")),
        fc1_bias(
          op::load_from_buffer(reinterpret_cast<Buffer>(fc1_bias_data.data()),
            {intermediate_size}, DType::FP32)
            .set_name("mlp.fc1.bias")),
        fc2_weight(
          op::load_from_buffer(reinterpret_cast<Buffer>(fc2_weight_data.data()),
            {hidden_size, intermediate_size}, DType::FP32)
            .set_name("mlp.fc2.weight")),
        fc2_bias(
          op::load_from_buffer(reinterpret_cast<Buffer>(fc2_bias_data.data()),
            {hidden_size}, DType::FP32)
            .set_name("mlp.fc2.bias")) {}

  Tensor forward(Tensor input) {
    // input: [seq_len, hidden_size] (standard layout)
    // FC1: [seq_len, hidden_size] @ [intermediate_size, hidden_size].T
    //    = [seq_len, hidden_size] @ [hidden_size, intermediate_size]
    //    = [seq_len, intermediate_size]
    auto fc1_out =
      op::mat_mul(false, true)(input, fc1_weight).set_name("mlp.fc1.mm");
    fc1_out = op::add(fc1_out, fc1_bias).set_name("mlp.fc1.add");
    fc1_out = op::gelu()(fc1_out).set_name("mlp.gelu");

    // FC2: [seq_len, intermediate_size] @ [hidden_size, intermediate_size].T
    //    = [seq_len, intermediate_size] @ [intermediate_size, hidden_size]
    //    = [seq_len, hidden_size]
    auto fc2_out =
      op::mat_mul(false, true)(fc1_out, fc2_weight).set_name("mlp.fc2.mm");
    fc2_out = op::add(fc2_out, fc2_bias).set_name("mlp.fc2.add");

    return fc2_out;
  }

  std::vector<float> forward_cpu(const std::vector<float> &input, int seq_len) {
    std::vector<float> fc1_out(seq_len * intermediate_size);

    // FC1: [seq_len, hidden_size] @ [intermediate_size, hidden_size].T
    // Standard layout: input[s * hidden_size + h]
    for (int s = 0; s < seq_len; ++s) {
      for (int i = 0; i < intermediate_size; ++i) {
        float sum = 0.0f;
        for (int h = 0; h < hidden_size; ++h) {
          sum +=
            input[s * hidden_size + h] * fc1_weight_data[i * hidden_size + h];
        }
        fc1_out[s * intermediate_size + i] = sum + fc1_bias_data[i];
      }
    }

    // GELU(tanh approximation)
    for (int i = 0; i < seq_len * intermediate_size; ++i) {
      float x  = fc1_out[i];
      float x3 = x * x * x;
      float tanh_arg =
        std::sqrt(2.0f / std::numbers::pi_v<float>) * (x + 0.044715f * x3);
      float tanh_val = std::tanh(tanh_arg);
      fc1_out[i]     = 0.5f * x * (1.0f + tanh_val);
    }

    // FC2: [seq_len, intermediate_size] @ [hidden_size, intermediate_size].T
    std::vector<float> output(seq_len * hidden_size);
    for (int s = 0; s < seq_len; ++s) {
      for (int h = 0; h < hidden_size; ++h) {
        float sum = 0.0f;
        for (int i = 0; i < intermediate_size; ++i) {
          sum += fc1_out[s * intermediate_size + i]
            * fc2_weight_data[h * intermediate_size + i];
        }
        output[s * hidden_size + h] = sum + fc2_bias_data[h];
      }
    }

    return output;
  }
};

// Vision Transformer Block (Simplified: LayerNorm + MLP only, no attention for
// now)
struct VisionTransformerBlock {
  int                hidden_size;
  std::vector<float> norm1_weight_data;
  std::vector<float> norm1_bias_data;
  std::vector<float> norm2_weight_data;
  std::vector<float> norm2_bias_data;
  Tensor             norm1_weight;
  Tensor             norm1_bias;
  Tensor             norm2_weight;
  Tensor             norm2_bias;
  VisionMLP          mlp;

  VisionTransformerBlock(int hidden_size, int intermediate_size)
      : hidden_size(hidden_size),
        norm1_weight_data(create_random_buffer(hidden_size, 1.0f)),
        norm1_bias_data(create_random_buffer(hidden_size)),
        norm2_weight_data(create_random_buffer(hidden_size, 1.0f)),
        norm2_bias_data(create_random_buffer(hidden_size)),
        norm1_weight(op::load_from_buffer(
          reinterpret_cast<Buffer>(norm1_weight_data.data()), {hidden_size},
          DType::FP32)
                       .set_name("norm1.weight")),
        norm1_bias(
          op::load_from_buffer(reinterpret_cast<Buffer>(norm1_bias_data.data()),
            {hidden_size}, DType::FP32)
            .set_name("norm1.bias")),
        norm2_weight(op::load_from_buffer(
          reinterpret_cast<Buffer>(norm2_weight_data.data()), {hidden_size},
          DType::FP32)
                       .set_name("norm2.weight")),
        norm2_bias(
          op::load_from_buffer(reinterpret_cast<Buffer>(norm2_bias_data.data()),
            {hidden_size}, DType::FP32)
            .set_name("norm2.bias")),
        mlp(hidden_size, intermediate_size) {}

  Tensor forward(Tensor input) {
    // input: [seq_len, hidden_size] (standard layout)
    // Full ViT block: LayerNorm -> MLP -> Residual -> LayerNorm

    auto norm1_out =
      op::layer_norm(hidden_size)(input, norm1_weight, norm1_bias)
        .set_name("norm1");
    auto mlp_out   = mlp.forward(norm1_out);
    auto residual1 = op::add(input, mlp_out).set_name("residual1");

    auto norm2_out =
      op::layer_norm(hidden_size)(residual1, norm2_weight, norm2_bias)
        .set_name("norm2");

    return norm2_out;
  }

  std::vector<float> forward_cpu(const std::vector<float> &input, int seq_len) {
    std::vector<float> norm1_out =
      layernorm_cpu(input, seq_len, norm1_weight_data, norm1_bias_data);
    std::vector<float> mlp_out = mlp.forward_cpu(norm1_out, seq_len);

    // Residual
    std::vector<float> residual1(seq_len * hidden_size);
    for (int i = 0; i < seq_len * hidden_size; ++i) {
      residual1[i] = input[i] + mlp_out[i];
    }

    std::vector<float> norm2_out =
      layernorm_cpu(residual1, seq_len, norm2_weight_data, norm2_bias_data);
    return norm2_out;
  }

  std::vector<float> layernorm_cpu(const std::vector<float> &input, int seq_len,
    const std::vector<float> &weight, const std::vector<float> &bias) {
    std::vector<float> output(seq_len * hidden_size);
    const float        eps = 1e-5f;

    // Standard layout: [seq_len, hidden_size]
    // input[s * hidden_size + i] = element at position (s, i)
    for (int s = 0; s < seq_len; ++s) {
      // Compute mean over hidden dimension
      float mean = 0.0f;
      for (int i = 0; i < hidden_size; ++i) {
        mean += input[s * hidden_size + i];
      }
      mean /= hidden_size;

      // Compute variance over hidden dimension
      float var = 0.0f;
      for (int i = 0; i < hidden_size; ++i) {
        float diff = input[s * hidden_size + i] - mean;
        var += diff * diff;
      }
      var /= hidden_size;

      // Normalize and scale
      float std = std::sqrt(var + eps);
      for (int i = 0; i < hidden_size; ++i) {
        output[s * hidden_size + i] =
          (input[s * hidden_size + i] - mean) / std * weight[i] + bias[i];
      }
    }

    return output;
  }
};

int main(int argc, char **argv) {
  // Parameters
  int hidden_size       = 128;
  int intermediate_size = 256;
  int seq_len           = 16;

  if (argc > 1)
    hidden_size = std::atoi(argv[1]);
  if (argc > 2)
    intermediate_size = std::atoi(argv[2]);
  if (argc > 3)
    seq_len = std::atoi(argv[3]);

  std::cout << "=== Vision Transformer Block Test ===" << std::endl;
  std::cout << "Hidden size: " << hidden_size << std::endl;
  std::cout << "Intermediate size: " << intermediate_size << std::endl;
  std::cout << "Sequence length: " << seq_len << std::endl;

  // Define input (use standard layout: [seq_len, hidden_size])
  auto input =
    op::create_input({seq_len, hidden_size}, DType::FP32).set_name("input");

  // Create ViT block
  VisionTransformerBlock block(hidden_size, intermediate_size);

  // Forward pass
  auto output = block.forward(input);

  // Build GE graph
  auto         device  = AscendDevice::from_env();
  Backend      backend = GEBackend(device);
  forch::Graph graph_ir({output});
  graph_ir.set_name("ge-vit-block");
  auto graph = backend.build(graph_ir);

  std::cout << "=== Compiling Graph ===" << std::endl;
  graph.compile();

  std::cout << "=== Loading Graph ===" << std::endl;
  graph.load(std::make_shared<forch::Device::Buffer>(
               device.allocate(graph.memory_requirements().input_bytes)),
    std::make_shared<forch::Device::Buffer>(
      device.allocate(graph.memory_requirements().output_bytes)));

  // Prepare random input (standard layout: [seq_len, hidden_size])
  auto input_data = create_random_buffer(seq_len * hidden_size);
  auto input_tensor =
    op::load_from_buffer(reinterpret_cast<Buffer>(input_data.data()),
      {seq_len, hidden_size}, DType::FP32)
      .set_name("input");

  std::cout << "=== Running Graph ===" << std::endl;
  auto outputs = graph.run({input_tensor});

  auto         host_output = outputs[0] | to_host(backend);
  const float *out_ptr =
    reinterpret_cast<const float *>(host_output.get_data());

  // CPU verification
  std::cout << "=== Running CPU Verification ===" << std::endl;

  // Print first 10 input values
  std::cout << "\n=== Input values (first 10) ===" << std::endl;
  for (int i = 0; i < 10; ++i) {
    std::cout << "input[" << i << "] = " << input_data[i] << std::endl;
  }

  // Print weight and bias
  std::cout << "\n=== LayerNorm weights (first 10) ===" << std::endl;
  for (int i = 0; i < std::min(10, hidden_size); ++i) {
    std::cout << "weight[" << i << "] = " << block.norm1_weight_data[i]
              << ", bias[" << i << "] = " << block.norm1_bias_data[i]
              << std::endl;
  }

  auto cpu_out = block.forward_cpu(input_data, seq_len);

  std::cout << "\n=== ViT Block output statistics ===" << std::endl;
  float cpu_mean = 0.0f, cpu_var = 0.0f;
  for (int i = 0; i < seq_len * hidden_size; ++i) {
    cpu_mean += cpu_out[i];
  }
  cpu_mean /= (seq_len * hidden_size);
  for (int i = 0; i < seq_len * hidden_size; ++i) {
    cpu_var += (cpu_out[i] - cpu_mean) * (cpu_out[i] - cpu_mean);
  }
  cpu_var /= (seq_len * hidden_size);
  std::cout << "CPU output mean: " << cpu_mean
            << ", std: " << std::sqrt(cpu_var) << std::endl;

  // Compare
  float max_diff = 0.0f;
  float sum_diff = 0.0f;
  for (int i = 0; i < seq_len * hidden_size; ++i) {
    float diff =
      std::abs(cpu_out[i] - out_ptr[i]) / (std::abs(cpu_out[i]) + 1e-6f);
    max_diff = std::max(max_diff, diff);
    sum_diff += diff;

    if (i < 10) { // Print first 10 values
      std::cout << "output[" << i << "]: cpu = " << cpu_out[i]
                << ", ge = " << out_ptr[i] << ", rel_diff = " << diff
                << std::endl;
    }
  }

  std::cout << "\nVerification Results:" << std::endl;
  std::cout << "Max Relative Difference: " << max_diff << std::endl;
  std::cout << "Mean Relative Difference: "
            << sum_diff / (seq_len * hidden_size) << std::endl;

  if (max_diff < 0.01f) {
    std::cout << "✅ TEST PASSED (max diff < 1%)" << std::endl;
    return 0;
  } else {
    std::cout << "❌ TEST FAILED (max diff >= 1%)" << std::endl;
    return 1;
  }
}
