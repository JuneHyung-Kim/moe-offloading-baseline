#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "edgemoe/sampler.h"
#include "edgemoe/session.h"
#include "edgemoe/tokenizer.h"

namespace {

void usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model PATH --prompt TEXT [options]\n"
        "  -n, --n-predict N   max new tokens (default 64)\n"
        "  --temp T            sampling temperature, 0 = greedy (default 0)\n"
        "  --top-k K           top-k (default 40)\n"
        "  --top-p P           top-p / nucleus (default 0.9)\n"
        "  --seed S            RNG seed (default random)\n"
        "  --chat              apply the model's chat template if present\n"
        "  --ctx N             max sequence length (default model context)\n"
        "  -t, --threads N     CPU compute threads (default: detected core count)\n"
        "  --tokens \"a,b,c\"    use these prompt token ids directly (skip the\n"
        "                      tokenizer; for evaluation against another engine)\n"
        "  --tokens-file PATH  read token ids (comma/space/newline separated) from\n"
        "                      a file; for long evaluation sequences\n"
        "  --dump-logits PATH  teacher-forced eval mode: write per-position\n"
        "                      logprobs to PATH (.logprobs) and exit (no generation)\n"
        "  --dump-topk K       top-k width stored per position by --dump-logits (default 64)\n"
        "  --metrics-json PATH write run telemetry as JSON to PATH\n"
        "  --cold-reads        drop each expert slice from the OS page cache after\n"
        "                      reading, so reads miss the cache and reach the storage\n"
        "                      device (benchmarking the uncached-read cost)\n"
        "  --cache-experts N   resident expert-cache capacity in slots (one slot = one\n"
        "                      expert's gate+up+down); 0 = off. Only misses reach flash.\n"
        "                      Must be >= n_expert.\n",
        prog);
}

std::vector<int> read_token_ids_file(const std::string& path) {
    std::vector<int> ids;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "ERROR: cannot open tokens-file %s\n", path.c_str()); return ids; }
    long cur = 0; bool have = false; int sign = 1;
    int c;
    while ((c = std::fgetc(f)) != EOF) {
        if (c == '-' && !have) { sign = -1; }
        else if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); have = true; }
        else if (have) { ids.push_back((int)(sign * cur)); cur = 0; have = false; sign = 1; }
    }
    if (have) ids.push_back((int)(sign * cur));
    std::fclose(f);
    return ids;
}

std::vector<int> parse_token_ids(const std::string& s) {
    std::vector<int> ids;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        std::string tok = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
        if (!tok.empty()) ids.push_back(std::atoi(tok.c_str()));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, prompt, raw_tokens, tokens_file, dump_logits, metrics_json;
    int   n_predict = 64;
    int   ctx       = 0;
    int   n_threads = 0;   // 0 => detect core count below
    int   dump_topk = 64;
    int   cache_experts = 0;
    bool  chat      = false;
    bool  cold_reads = false;
    edgemoe::Sampler::Params sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--prompt") prompt = next("--prompt");
        else if (a == "-n" || a == "--n-predict") n_predict = std::atoi(next("-n"));
        else if (a == "--temp") sp.temperature = (float)std::atof(next("--temp"));
        else if (a == "--top-k") sp.top_k = std::atoi(next("--top-k"));
        else if (a == "--top-p") sp.top_p = (float)std::atof(next("--top-p"));
        else if (a == "--seed") sp.seed = (uint64_t)std::strtoull(next("--seed"), nullptr, 10);
        else if (a == "--chat") chat = true;
        else if (a == "--ctx") ctx = std::atoi(next("--ctx"));
        else if (a == "-t" || a == "--threads") n_threads = std::atoi(next("--threads"));
        else if (a == "--tokens") raw_tokens = next("--tokens");
        else if (a == "--tokens-file") tokens_file = next("--tokens-file");
        else if (a == "--dump-logits") dump_logits = next("--dump-logits");
        else if (a == "--dump-topk") dump_topk = std::atoi(next("--dump-topk"));
        else if (a == "--metrics-json") metrics_json = next("--metrics-json");
        else if (a == "--cold-reads") cold_reads = true;
        else if (a == "--cache-experts") cache_experts = std::atoi(next("--cache-experts"));
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (model_path.empty() || (prompt.empty() && raw_tokens.empty() && tokens_file.empty())) {
        usage(argv[0]); return 2;
    }

    // The tokenizer is only needed to turn text into ids or ids back into text.
    // The evaluation path takes ids directly and never decodes, so it can run on
    // models shipped without a tokenizer (e.g. test fixtures).
    const bool ids_given     = !raw_tokens.empty() || !tokens_file.empty();
    const bool want_tokenizer = !ids_given || dump_logits.empty();
    edgemoe::Tokenizer tokenizer;
    bool have_tok = false;
    if (want_tokenizer) have_tok = tokenizer.load_from_gguf(model_path);
    if (!ids_given && !have_tok) {
        std::fprintf(stderr, "ERROR: failed to load tokenizer (needed to encode the text prompt)\n");
        return 1;
    }
    if (want_tokenizer && !have_tok) {
        std::fprintf(stderr, "note: no tokenizer in model; streaming raw token ids\n");
    }

    edgemoe::InferenceSession session;
    edgemoe::InferenceSession::Config cfg;
    cfg.model_path = model_path;
    cfg.max_seq_len = ctx;
    cfg.cold_reads = cold_reads;
    cfg.cache_experts = cache_experts;
    if (n_threads > 0) {
        cfg.n_threads = n_threads;
    } else {
        unsigned hw = std::thread::hardware_concurrency();
        cfg.n_threads = hw > 0 ? (int)hw : cfg.n_threads;
    }
    std::fprintf(stderr, "compute threads: %d%s\n", cfg.n_threads,
                 n_threads > 0 ? "" : " (auto)");
    if (!session.init(cfg)) {
        std::fprintf(stderr, "ERROR: failed to init session\n");
        return 1;
    }

    std::vector<int> tokens;
    if (!raw_tokens.empty()) {
        tokens = parse_token_ids(raw_tokens);   // evaluation path: ids given directly
    } else if (!tokens_file.empty()) {
        tokens = read_token_ids_file(tokens_file);  // evaluation path: ids from a file
    } else if (chat && have_tok && tokenizer.has_chat_template()) {
        tokens = tokenizer.apply_chat_template(prompt);
    }
    if (tokens.empty() && !prompt.empty()) tokens = tokenizer.encode(prompt, /*add_bos=*/true);
    if (tokens.empty()) {
        std::fprintf(stderr, "ERROR: no input tokens\n");
        return 1;
    }

    // Teacher-forced evaluation: dump per-position logprobs and exit. No
    // sampling or generation happens on this path.
    if (!dump_logits.empty()) {
        std::fprintf(stderr, "eval: %zu tokens, top-%d logprobs -> %s\n",
                     tokens.size(), dump_topk, dump_logits.c_str());
        if (!session.eval_logprobs(tokens, dump_topk, dump_logits)) {
            std::fprintf(stderr, "ERROR: eval_logprobs failed\n");
            return 1;
        }
        session.telemetry().print_summary();
        if (!metrics_json.empty()) session.telemetry().write_json(metrics_json);
        return 0;
    }

    std::fprintf(stderr, "prompt: %zu tokens [", tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i)
        std::fprintf(stderr, i ? ",%d" : "%d", tokens[i]);
    std::fprintf(stderr, "], generating up to %d...\n", n_predict);

    const int eos = !have_tok ? -1
                  : (chat && tokenizer.has_chat_template()) ? tokenizer.eot_id()
                                                            : tokenizer.eos_id();
    edgemoe::Sampler sampler(sp);
    std::string text;
    std::vector<int> gen = session.generate(
        tokens, n_predict, sampler, eos,
        [&](int tok) {
            if (have_tok) {
                std::string piece = tokenizer.decode(tok);
                text += piece;
                std::fputs(piece.c_str(), stderr);
            } else {
                std::fprintf(stderr, "%d ", tok);
            }
            std::fflush(stderr);
        });
    std::fputc('\n', stderr);

    session.telemetry().print_summary();
    if (!metrics_json.empty()) session.telemetry().write_json(metrics_json);

    std::fprintf(stderr, "generated ids [");
    for (size_t i = 0; i < gen.size(); ++i)
        std::fprintf(stderr, i ? ",%d" : "%d", gen[i]);
    std::fprintf(stderr, "]\n");

    // stdout = full generated text (for piping).
    std::fputs(text.c_str(), stdout);
    std::fputc('\n', stdout);
    return 0;
}
