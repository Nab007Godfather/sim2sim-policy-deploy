// Checks the C++ MLP against the Python/PyTorch reference outputs stored in golden.bin,
// and that malformed policy files are rejected instead of loaded.
//
// usage: parity_test policy.bin golden.bin
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "sim2sim/mlp.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

std::vector<char> read_all(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

bool load_bytes(const std::vector<char>& bytes, const std::string& tmp_path) {
  std::ofstream(tmp_path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  sim2sim::Mlp mlp;
  return mlp.load(tmp_path);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s policy.bin golden.bin\n", argv[0]);
    return 2;
  }
  const std::string policy_path = argv[1];

  sim2sim::Mlp mlp;
  std::string error;
  check(mlp.load(policy_path, &error), "policy loads");
  if (failures != 0) {
    std::fprintf(stderr, "load error: %s\n", error.c_str());
    return 1;
  }

  std::ifstream golden(argv[2], std::ios::binary);
  std::int32_t header[3];
  golden.read(reinterpret_cast<char*>(header), sizeof header);
  const int n = header[0], in_dim = header[1], out_dim = header[2];
  check(in_dim == mlp.in_dim() && out_dim == mlp.out_dim(), "golden dimensions match policy");

  std::vector<float> inputs(static_cast<std::size_t>(n) * in_dim);
  std::vector<float> expected(static_cast<std::size_t>(n) * out_dim);
  golden.read(reinterpret_cast<char*>(inputs.data()), static_cast<std::streamsize>(inputs.size() * 4));
  golden.read(reinterpret_cast<char*>(expected.data()), static_cast<std::streamsize>(expected.size() * 4));
  check(static_cast<bool>(golden), "golden file is complete");

  std::vector<float> out(out_dim);
  float worst = 0.0f;
  for (int s = 0; s < n; ++s) {
    mlp.forward(&inputs[static_cast<std::size_t>(s) * in_dim], out.data());
    for (int k = 0; k < out_dim; ++k) {
      worst = std::fmax(worst, std::fabs(out[k] - expected[static_cast<std::size_t>(s) * out_dim + k]));
    }
  }
  std::printf("max |C++ - Python| over %d samples: %.3e\n", n, static_cast<double>(worst));
  check(worst < 1e-5f, "forward pass matches the Python reference to 1e-5");

  // Malformed files must be rejected.
  const std::string tmp = "parity_test_tmp.bin";
  const std::vector<char> good = read_all(policy_path);
  auto bad_magic = good;
  bad_magic[0] = 'X';
  check(!load_bytes(bad_magic, tmp), "bad magic is rejected");
  auto truncated = good;
  truncated.resize(good.size() - 3);
  check(!load_bytes(truncated, tmp), "truncated file is rejected");
  auto trailing = good;
  trailing.push_back(0);
  check(!load_bytes(trailing, tmp), "trailing bytes are rejected");
  sim2sim::Mlp missing;
  check(!missing.load("does_not_exist.bin"), "missing file is rejected");
  std::remove(tmp.c_str());

  std::printf(failures == 0 ? "all checks passed\n" : "%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
