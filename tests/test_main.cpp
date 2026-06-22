#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-cpu.h"

#include "edgemoe/executor.h"
#include "edgemoe/expert_store.h"
#include "edgemoe/kv_cache.h"
#include "edgemoe/manifest.h"
#include "edgemoe/resident_weights.h"
#include "edgemoe/sampler.h"
#include "edgemoe/session.h"
#include "edgemoe/version.h"

// Expected values mirror the constants in tests/create_test_gguf.py. Keep both
// in sync when the fixture changes.
namespace {
constexpr int N_LAYERS = 2;
constexpr int N_EMBD = 32;
constexpr int N_HEADS = 4;
constexpr int N_KV_HEADS = 2;
constexpr int HEAD_DIM = 12;
constexpr int N_EXPERT = 8;
constexpr int N_EXPERT_USED = 2;
constexpr int N_FF_EXP = 16;
constexpr int VOCAB_SIZE = 64;

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

template <typename A, typename B>
void check_eq(A got, B expected, const char* what) {
    if (got != (A)expected) {
        std::fprintf(stderr, "FAIL: %s (got %lld, expected %lld)\n", what,
                     (long long)got, (long long)expected);
        ++g_failures;
    }
}

// Read [offset, offset+size) from the GGUF file directly, for byte-exact
// comparison against what ResidentWeights loaded into the backend buffer.
std::vector<char> read_file_range(const char* path, size_t offset, size_t size) {
    std::vector<char> buf(size);
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return {};
    size_t done = 0;
    while (done < size) {
        ssize_t n = ::pread(fd, buf.data() + done, size - done, (off_t)(offset + done));
        if (n <= 0) break;
        done += (size_t)n;
    }
    ::close(fd);
    if (done != size) return {};
    return buf;
}

// Parse the numpy reference sidecar: each line is "label val0 val1 ...".
std::map<std::string, std::vector<double>> parse_ref(const std::string& path) {
    std::map<std::string, std::vector<double>> ref;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string label;
        if (!(ss >> label)) continue;
        std::vector<double> vals;
        double v;
        while (ss >> v) vals.push_back(v);
        ref[label] = std::move(vals);
    }
    return ref;
}

bool close_to(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

// Verify a resident tensor's data is byte-identical to the file region it came
// from (exercises the descriptor + alloc + pread + backend_tensor_set path).
void check_resident_matches_file(const edgemoe::ResidentWeights& rw,
                                 const edgemoe::ModelManifest& manifest,
                                 const char* path, const char* name) {
    ggml_tensor* t = rw.get(name);
    const edgemoe::TensorMeta* m = manifest.get(name);
    if (!t || !m) {
        std::fprintf(stderr, "FAIL: resident tensor %s missing\n", name);
        ++g_failures;
        return;
    }
    std::vector<char> from_file = read_file_range(path, m->file_offset, m->byte_size);
    std::vector<char> from_buf(m->byte_size);
    ggml_backend_tensor_get(t, from_buf.data(), 0, m->byte_size);
    bool ok = from_file.size() == m->byte_size &&
              std::memcmp(from_file.data(), from_buf.data(), m->byte_size) == 0;
    check(ok, name);
}
}  // namespace

int main(int argc, char** argv) {
    std::printf("edgemoe %s\n", edgemoe::kVersion);

    const char* path = argc > 1 ? argv[1] : "tests/tiny_qwen3moe.gguf";

    edgemoe::ModelManifest manifest;
    if (!manifest.load(path)) {
        std::fprintf(stderr, "FAIL: could not load manifest from %s\n", path);
        return 1;
    }
    manifest.print_summary();

    const edgemoe::ModelConfig& c = manifest.config();
    check_eq(c.arch_name == "qwen3moe", true, "arch_name == qwen3moe");
    check_eq(c.n_layers, N_LAYERS, "n_layers");
    check_eq(c.n_embd, N_EMBD, "n_embd");
    check_eq(c.n_heads, N_HEADS, "n_heads");
    check_eq(c.n_kv_heads, N_KV_HEADS, "n_kv_heads");
    check_eq(c.head_dim, HEAD_DIM, "head_dim");
    check_eq(c.n_expert, N_EXPERT, "n_expert");
    check_eq(c.n_expert_used, N_EXPERT_USED, "n_expert_used");
    check_eq(c.n_ff_exp, N_FF_EXP, "n_ff_exp");
    check_eq(c.vocab_size, VOCAB_SIZE, "vocab_size");
    check(c.expert_weights_norm, "expert_weights_norm == true");

    // A representative non-expert tensor.
    const edgemoe::TensorMeta* q = manifest.get("blk.0.attn_q.weight");
    check(q != nullptr, "blk.0.attn_q.weight present");
    if (q) {
        check(!q->is_expert, "attn_q is not an expert tensor");
        check_eq(q->ne[0], N_EMBD, "attn_q ne[0] == n_embd");
        check_eq(q->ne[1], N_HEADS * HEAD_DIM, "attn_q ne[1] == n_heads*head_dim");
    }

    // 1D norms must never be flagged as experts (structure-based detection
    // guards against names like ffn_norm_exps.weight that share the suffix).
    const edgemoe::TensorMeta* fn = manifest.get("blk.0.ffn_norm.weight");
    check(fn != nullptr, "blk.0.ffn_norm.weight present");
    if (fn) {
        check_eq(fn->n_dims, 1, "ffn_norm is 1D");
        check(!fn->is_expert, "ffn_norm is not an expert tensor");
    }

    // Expert stacks: shape, expert flag, and per-expert slice arithmetic.
    for (const char* base : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
        std::string name = std::string("blk.1.") + base + ".weight";
        const edgemoe::TensorMeta* e = manifest.get(name);
        check(e != nullptr, name.c_str());
        if (!e) continue;
        check(e->is_expert, "expert stack flagged is_expert");
        check_eq(e->ne[2], N_EXPERT, "expert stack ne[2] == n_expert");
        check_eq(e->expert_stride, e->byte_size / N_EXPERT, "expert_stride == byte_size/n_expert");
        // Slices are contiguous: expert e starts file_offset + e*stride.
        for (int i = 0; i < N_EXPERT; ++i) {
            size_t off = edgemoe::ModelManifest::expert_offset(*e, i);
            check_eq(off, e->file_offset + (size_t)i * e->expert_stride, "expert_offset(i)");
        }
        // The whole tensor is exactly n_expert contiguous slices.
        check_eq(e->expert_stride * N_EXPERT, e->byte_size, "stride*n_expert == byte_size");
    }

    // ffn_down_exps stores ne = [n_ff_exp, n_embd, n_expert].
    const edgemoe::TensorMeta* down = manifest.get("blk.0.ffn_down_exps.weight");
    if (down) {
        check_eq(down->ne[0], N_FF_EXP, "ffn_down_exps ne[0] == n_ff_exp");
        check_eq(down->ne[1], N_EMBD, "ffn_down_exps ne[1] == n_embd");
    }

    // --- compact_experts: unique set + remap invariants ---
    {
        std::vector<int32_t> selected = {3, 7, 3, 1, 7, 3};  // k*n_tokens, with repeats
        edgemoe::ExpertSelection es = edgemoe::compact_experts(selected);
        check_eq(es.unique.size(), (size_t)3, "compact unique count {1,3,7}");
        bool sorted_ok = es.unique == std::vector<int>({1, 3, 7});
        check(sorted_ok, "compact unique sorted ascending");
        bool inv = es.remapped.size() == selected.size();
        for (size_t i = 0; inv && i < selected.size(); ++i)
            inv = es.unique[es.remapped[i]] == selected[i];
        check(inv, "compact invariant selected[i]==unique[remapped[i]]");
    }

    // --- ExpertStore: slices loaded from flash are byte-identical to the file ---
    {
        edgemoe::ExpertStore store;
        check(store.open(path), "ExpertStore::open");
        const edgemoe::TensorMeta* gate = manifest.get("blk.0.ffn_gate_exps.weight");
        check(gate != nullptr && gate->is_expert, "gate expert stack present");
        if (gate && gate->is_expert) {
            // Independent full-tensor read for comparison.
            std::vector<char> full = read_file_range(path, gate->file_offset, gate->byte_size);
            std::vector<int> want = {2, 5, 6};  // a subset, out of file order on purpose
            std::vector<char> dst(want.size() * gate->expert_stride);
            check(store.load_slices(*gate, want, dst.data()), "load_slices");
            bool ok = full.size() == gate->byte_size;
            for (size_t c = 0; ok && c < want.size(); ++c) {
                const char* got = dst.data() + c * gate->expert_stride;
                const char* ref = full.data() + (size_t)want[c] * gate->expert_stride;
                ok = std::memcmp(got, ref, gate->expert_stride) == 0;
            }
            check(ok, "loaded slices match file slices byte-for-byte");
            check_eq(store.bytes_read(), want.size() * gate->expert_stride, "bytes_read accounting");
        }
        store.close();
    }

    // --- ResidentWeights: all non-expert tensors loaded into a backend buffer ---
    ggml_backend_t backend = ggml_backend_cpu_init();
    check(backend != nullptr, "cpu backend init");
    if (backend) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        edgemoe::ResidentWeights rw;
        check(rw.load(manifest, path, buft), "ResidentWeights::load");

        // Experts are excluded; everything else is resident. 3 expert stacks/layer.
        const size_t expected_resident = manifest.tensor_count() - (size_t)3 * N_LAYERS;
        check_eq(rw.tensor_count(), expected_resident, "resident tensor count");
        check(rw.get("token_embd.weight") != nullptr, "token_embd is resident");
        check(rw.get("blk.0.ffn_gate_inp.weight") != nullptr, "router is resident");
        check(rw.get("output.weight") != nullptr, "lm head is resident");
        check(rw.get("blk.0.ffn_gate_exps.weight") == nullptr, "expert stack NOT resident");

        // Data must be byte-identical to the file.
        check_resident_matches_file(rw, manifest, path, "token_embd.weight");
        check_resident_matches_file(rw, manifest, path, "blk.1.attn_output.weight");
        check_resident_matches_file(rw, manifest, path, "output.weight");

        // --- KVCacheManager: uniform FP16 per-layer K/V ---
        const int kv_max_seq = 64;
        edgemoe::KVCacheManager kv;
        check(kv.init(c, kv_max_seq, buft), "KVCacheManager::init");
        check_eq(kv.max_seq_len(), kv_max_seq, "kv max_seq_len");
        check_eq(kv.seq_len(), 0, "kv initial seq_len");
        if (ggml_tensor* k0 = kv.k(0)) {
            check_eq(k0->type, GGML_TYPE_F16, "kv K is F16");
            check_eq(k0->ne[0], c.n_kv_heads * c.head_dim, "kv K ne[0] == n_kv_heads*head_dim");
            check_eq(k0->ne[1], kv_max_seq, "kv K ne[1] == max_seq_len");
        }
        check(kv.k(0) != kv.k(1), "per-layer K tensors are distinct");
        // Expected total bytes: 2 (K+V) * layers * n_embd_gqa * max_seq * 2 bytes.
        size_t expect_kv = (size_t)2 * c.n_layers * (c.n_kv_heads * c.head_dim) *
                           kv_max_seq * sizeof(ggml_fp16_t);
        check_eq(kv.total_bytes(), expect_kv, "kv total_bytes");
        kv.advance();
        kv.advance(3);
        check_eq(kv.seq_len(), 4, "kv advance");

        // --- Graph A (attention + router) vs numpy reference ---
        std::string ref_path = std::string(path);
        size_t dot = ref_path.rfind(".gguf");
        if (dot != std::string::npos) ref_path.replace(dot, 5, ".ref");
        auto ref = parse_ref(ref_path);
        check(ref.count("input_hidden") > 0, "ref file parsed");

        if (ref.count("input_hidden")) {
            edgemoe::KVCacheManager kv2;
            kv2.init(c, kv_max_seq, buft);
            edgemoe::BlockExecutor exec;
            check(exec.init(manifest, rw, kv2, path, backend, buft, /*max_tokens=*/8), "executor init");

            const std::vector<double>& h_in = ref["input_hidden"];
            std::vector<float> h_in_f(h_in.begin(), h_in.end());

            for (int L = 0; L < N_LAYERS; ++L) {
                kv2.set_seq_len(0);
                exec.set_hidden(h_in_f.data(), 1);
                edgemoe::AttnRouterResult r;
                std::string tag = "layer" + std::to_string(L);
                check(exec.run_attn_router(L, /*n_tokens=*/1, /*start_pos=*/0, r),
                      (tag + " run_attn_router").c_str());
                check_eq(r.k, N_EXPERT_USED, (tag + " k").c_str());

                // post-attention hidden matches reference
                std::vector<float> sa(N_EMBD);
                exec.get_hidden(sa.data(), 1);
                const auto& sa_ref = ref[tag + "_sa_out"];
                bool sa_ok = sa_ref.size() == (size_t)N_EMBD;
                for (int i = 0; sa_ok && i < N_EMBD; ++i) sa_ok = close_to(sa[i], sa_ref[i], 1e-3);
                check(sa_ok, (tag + " sa_out matches reference").c_str());

                // selected experts (as a set) + combine weights match reference
                const auto& sel_ref = ref[tag + "_selected"];
                const auto& w_ref   = ref[tag + "_weights"];
                std::map<int, double> got, want;
                for (int j = 0; j < r.k; ++j) got[r.selected[j]] = r.weights[j];
                for (size_t j = 0; j < sel_ref.size(); ++j) want[(int)sel_ref[j]] = w_ref[j];
                bool sel_ok = got.size() == want.size();
                for (auto& kvp : want) {
                    auto it = got.find(kvp.first);
                    if (it == got.end() || !close_to(it->second, kvp.second, 2e-3)) sel_ok = false;
                }
                check(sel_ok, (tag + " router selection+weights match reference").c_str());

                // Expert stage (Graph B): full layer output vs reference.
                check(exec.run_experts(L, r), (tag + " run_experts").c_str());
                std::vector<float> lo(N_EMBD);
                exec.get_hidden(lo.data(), 1);
                const auto& lo_ref = ref[tag + "_out"];
                bool lo_ok = lo_ref.size() == (size_t)N_EMBD;
                for (int i = 0; lo_ok && i < N_EMBD; ++i) lo_ok = close_to(lo[i], lo_ref[i], 1e-2);
                check(lo_ok, (tag + " layer output matches reference").c_str());
            }
            // Full-model forward -> logits vs reference (single token).
            if (ref.count("logits")) {
                int tok = (int)ref["logits_token"][0];
                int32_t t = tok;
                kv2.set_seq_len(0);
                check(exec.forward(&t, 1, 0), "full forward");
                std::vector<float> logits(c.vocab_size);
                check(exec.compute_logits(logits.data(), 0), "compute_logits");
                const auto& lref = ref["logits"];
                bool lg_ok = lref.size() == (size_t)c.vocab_size;
                double max_err = 0;
                for (int i = 0; lg_ok && i < c.vocab_size; ++i)
                    max_err = std::max(max_err, std::fabs(logits[i] - lref[i]));
                check(lg_ok && max_err <= 5e-2, "logits match reference");
                // argmax (the greedy next token) must match exactly.
                int am_got = 0, am_ref = 0;
                for (int i = 1; i < c.vocab_size; ++i) {
                    if (logits[i] > logits[am_got]) am_got = i;
                    if (lref[i] > lref[am_ref]) am_ref = i;
                }
                check_eq(am_got, am_ref, "greedy argmax matches reference");
            }

            // Multi-token structural sanity: exercises the causal mask, RoPE,
            // and attention scores (not covered by the single-token reference).
            // Full multi-token numerics are validated end-to-end later.
            {
                const int nt = 2;
                std::vector<float> h2((size_t)N_EMBD * nt);
                for (int i = 0; i < N_EMBD * nt; ++i) h2[i] = h_in_f[i % N_EMBD] * (1 + 0.1f * (i % 3));
                kv2.set_seq_len(0);
                exec.set_hidden(h2.data(), nt);
                edgemoe::AttnRouterResult r;
                check(exec.run_attn_router(0, nt, 0, r), "multi-token run_attn_router");
                bool ok = (r.n_tokens == nt);
                for (int t = 0; t < nt && ok; ++t) {
                    double sum = 0;
                    for (int j = 0; j < r.k; ++j) {
                        int e = r.selected[(size_t)t * r.k + j];
                        if (e < 0 || e >= N_EXPERT) ok = false;
                        double wv = r.weights[(size_t)t * r.k + j];
                        if (!std::isfinite(wv)) ok = false;
                        sum += wv;
                    }
                    if (!close_to(sum, 1.0, 1e-4)) ok = false;  // expert_weights_norm
                }
                std::vector<float> sa2((size_t)N_EMBD * nt);
                exec.get_hidden(sa2.data(), nt);
                for (float x : sa2) if (!std::isfinite(x)) ok = false;
                check(ok, "multi-token selection valid + weights normalized + finite hidden");
            }

            exec.destroy();
            kv2.destroy();
        }

        kv.destroy();
        rw.destroy();
        ggml_backend_free(backend);
    }

    // --- InferenceSession: greedy generation loop (prefill + decode) ---
    {
        auto run = [&]() {
            edgemoe::InferenceSession s;
            edgemoe::InferenceSession::Config cf;
            cf.model_path = path;
            cf.max_seq_len = 32;
            if (!s.init(cf)) return std::vector<int>{};
            edgemoe::Sampler greedy;  // default temperature 0 => argmax
            std::vector<int> prompt = {7, 3, 1};
            return s.generate(prompt, 5, greedy, /*eos=*/-1);
        };
        std::vector<int> a = run();
        std::vector<int> b = run();
        check_eq(a.size(), (size_t)5, "generated 5 tokens");
        bool valid = !a.empty();
        for (int t : a) if (t < 0 || t >= c.vocab_size) valid = false;
        check(valid, "generated tokens are valid ids");
        check(a == b, "greedy generation is deterministic");

        // Telemetry must surface the always-resident footprint and expert I/O.
        edgemoe::InferenceSession s;
        edgemoe::InferenceSession::Config cf;
        cf.model_path = path;
        cf.max_seq_len = 32;
        if (s.init(cf)) {
            edgemoe::Sampler greedy;
            std::vector<int> prompt = {7, 3, 1};
            s.generate(prompt, 5, greedy, -1);
            const edgemoe::Telemetry& tm = s.telemetry();
            check(tm.resident_bytes > 0, "telemetry resident footprint > 0");
            check(tm.kv_bytes > 0, "telemetry kv footprint > 0");
            check(tm.prefill_tokens == 3, "telemetry prefill token count");
            check(tm.decode_steps == 4, "telemetry decode step count");
            check(tm.expert_bytes > 0, "telemetry expert I/O bytes > 0");
        }
    }

    if (g_failures == 0) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "%d test(s) FAILED\n", g_failures);
    return 1;
}
