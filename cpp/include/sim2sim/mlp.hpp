// Fixed-size tanh MLP for real-time inference. Header-only, no dependencies.
//
// File format: see src/sim2sim/policy_io.py. load() allocates; forward() never does,
// so it is safe to call from a real-time control loop once the policy is loaded.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "policy files are little-endian; add byte swapping for big-endian hosts"
#endif

namespace sim2sim {

class Mlp {
 public:
  // Returns false (and fills *error if given) when the file is missing or malformed.
  bool load(const std::string& path, std::string* error = nullptr) {
    auto fail = [&](const std::string& message) {
      if (error != nullptr) *error = message;
      layers_.clear();
      return false;
    };

    std::ifstream file(path, std::ios::binary);
    if (!file) return fail("cannot open " + path);

    char magic[4];
    std::int32_t n_layers = 0;
    file.read(magic, 4);
    file.read(reinterpret_cast<char*>(&n_layers), 4);
    if (!file || std::memcmp(magic, "MLP1", 4) != 0) return fail("bad magic");
    if (n_layers < 1 || n_layers > 16) return fail("implausible layer count");

    layers_.clear();
    int max_width = 0;
    for (int i = 0; i < n_layers; ++i) {
      std::int32_t dims[2];
      file.read(reinterpret_cast<char*>(dims), 8);
      if (!file) return fail("truncated file");
      Layer layer;
      layer.in = dims[0];
      layer.out = dims[1];
      if (layer.in < 1 || layer.in > 4096 || layer.out < 1 || layer.out > 4096) {
        return fail("implausible layer size");
      }
      if (!layers_.empty() && layer.in != layers_.back().out) {
        return fail("layer dimensions do not chain");
      }
      layer.w.resize(static_cast<std::size_t>(layer.in) * layer.out);
      layer.b.resize(layer.out);
      file.read(reinterpret_cast<char*>(layer.w.data()),
                static_cast<std::streamsize>(layer.w.size() * sizeof(float)));
      file.read(reinterpret_cast<char*>(layer.b.data()),
                static_cast<std::streamsize>(layer.b.size() * sizeof(float)));
      if (!file) return fail("truncated file");
      max_width = std::max({max_width, layer.in, layer.out});
      layers_.push_back(std::move(layer));
    }
    file.peek();
    if (!file.eof()) return fail("trailing bytes after last layer");

    buf_a_.assign(max_width, 0.0f);
    buf_b_.assign(max_width, 0.0f);
    return true;
  }

  int in_dim() const noexcept { return layers_.empty() ? 0 : layers_.front().in; }
  int out_dim() const noexcept { return layers_.empty() ? 0 : layers_.back().out; }

  // `in` holds in_dim() floats, `out` holds out_dim() floats. Raw network output (unclipped).
  void forward(const float* in, float* out) noexcept {
    float* src = buf_a_.data();
    float* dst = buf_b_.data();
    std::memcpy(src, in, sizeof(float) * layers_.front().in);
    for (std::size_t li = 0; li < layers_.size(); ++li) {
      const Layer& layer = layers_[li];
      const bool hidden = li + 1 < layers_.size();
      for (int o = 0; o < layer.out; ++o) {
        const float* row = layer.w.data() + static_cast<std::size_t>(o) * layer.in;
        float acc = layer.b[o];
        for (int i = 0; i < layer.in; ++i) acc += row[i] * src[i];
        dst[o] = hidden ? std::tanh(acc) : acc;
      }
      std::swap(src, dst);
    }
    std::memcpy(out, src, sizeof(float) * layers_.back().out);
  }

 private:
  struct Layer {
    int in = 0;
    int out = 0;
    std::vector<float> w;
    std::vector<float> b;
  };
  std::vector<Layer> layers_;
  std::vector<float> buf_a_;
  std::vector<float> buf_b_;
};

}  // namespace sim2sim
