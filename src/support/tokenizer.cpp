#include "edgemoe/tokenizer.h"

#include "gguf.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <queue>

namespace edgemoe {

// ===== Shared UTF-8 helpers =====

std::vector<std::string> Tokenizer::utf8_chars(const std::string& s) {
    std::vector<std::string> chars;
    for (size_t i = 0; i < s.size(); ) {
        int len = 1;
        unsigned char c = s[i];
        if      ((c & 0x80) == 0x00) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        chars.push_back(s.substr(i, len));
        i += len;
    }
    return chars;
}

// ===== GPT-2 byte-to-unicode mapping (BPE path) =====

void Tokenizer::build_byte_unicode_map() {
    bool direct[256] = {};
    for (int i =  33; i <= 126; i++) direct[i] = true;
    for (int i = 161; i <= 172; i++) direct[i] = true;
    for (int i = 174; i <= 255; i++) direct[i] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; b++) {
        int cp = direct[b] ? b : next_cp++;
        char buf[5] = {};
        if (cp < 0x80) {
            buf[0] = (char)cp;
        } else if (cp < 0x800) {
            buf[0] = (char)(0xC0 | (cp >> 6));
            buf[1] = (char)(0x80 | (cp & 0x3F));
        } else {
            buf[0] = (char)(0xE0 | (cp >> 12));
            buf[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
            buf[2] = (char)(0x80 | (cp & 0x3F));
        }
        byte_to_unicode_[b] = buf;
        unicode_to_byte_[buf] = (uint8_t)b;
    }
}

// ===== GGUF loading (with Kind dispatch) =====

bool Tokenizer::load_from_gguf(const std::string& path) {
    gguf_init_params params = {};
    params.no_alloc = true;
    params.ctx = nullptr;

    gguf_context* ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        fprintf(stderr, "ERROR: tokenizer failed to open GGUF: %s\n", path.c_str());
        return false;
    }

    // Dispatch on tokenizer.ggml.model. "gpt2" -> byte-BPE, "llama" / "gemma4"
    // -> SPM. Gemma 4 GGUFs tag their SentencePiece vocab with "gemma4" (some
    // Gemma 3 variants similarly use "gemma3"); under the hood both share the
    // llama SPM format, so we treat them as aliases.
    {
        int64_t k = gguf_find_key(ctx, "tokenizer.ggml.model");
        if (k < 0) {
            fprintf(stderr, "ERROR: tokenizer.ggml.model missing in GGUF\n");
            gguf_free(ctx);
            return false;
        }
        std::string tk_model = gguf_get_val_str(ctx, k);
        if      (tk_model == "gpt2")   kind_ = Kind::BPE_BYTE;
        else if (tk_model == "llama")  kind_ = Kind::SPM;
        else if (tk_model == "gemma3") kind_ = Kind::SPM;
        else if (tk_model == "gemma4") kind_ = Kind::SPM;
        else {
            fprintf(stderr, "ERROR: unsupported tokenizer.ggml.model '%s'\n",
                    tk_model.c_str());
            gguf_free(ctx);
            return false;
        }
    }

    // Vocabulary (shared)
    int64_t tokens_key = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (tokens_key < 0) {
        fprintf(stderr, "ERROR: no tokenizer.ggml.tokens in GGUF\n");
        gguf_free(ctx);
        return false;
    }
    size_t n_vocab = gguf_get_arr_n(ctx, tokens_key);
    id_to_token_.resize(n_vocab);
    token_to_id_.reserve(n_vocab);
    for (size_t i = 0; i < n_vocab; i++) {
        id_to_token_[i] = gguf_get_arr_str(ctx, tokens_key, (int)i);
        if (token_to_id_.find(id_to_token_[i]) == token_to_id_.end()) {
            token_to_id_[id_to_token_[i]] = (int)i;
        }
    }

    // Kind-specific arrays
    if (kind_ == Kind::BPE_BYTE) {
        build_byte_unicode_map();
        int64_t merges_key = gguf_find_key(ctx, "tokenizer.ggml.merges");
        if (merges_key >= 0) {
            size_t n_merges = gguf_get_arr_n(ctx, merges_key);
            for (size_t i = 0; i < n_merges; i++) {
                bpe_ranks_[gguf_get_arr_str(ctx, merges_key, (int)i)] = (int)i;
            }
        }
    } else {
        // SPM: need scores + token_type for bigram merge and byte fallback.
        int64_t scores_key = gguf_find_key(ctx, "tokenizer.ggml.scores");
        if (scores_key < 0) {
            fprintf(stderr, "ERROR: SPM tokenizer missing tokenizer.ggml.scores\n");
            gguf_free(ctx);
            return false;
        }
        const float* scores = (const float*)gguf_get_arr_data(ctx, scores_key);
        spm_scores_.assign(scores, scores + n_vocab);
        int64_t types_key = gguf_find_key(ctx, "tokenizer.ggml.token_type");
        if (types_key >= 0) {
            const int32_t* types = (const int32_t*)gguf_get_arr_data(ctx, types_key);
            spm_token_type_.assign(types, types + n_vocab);
        }
        int64_t asp_key = gguf_find_key(ctx, "tokenizer.ggml.add_space_prefix");
        if (asp_key >= 0) add_space_prefix_ = gguf_get_val_bool(ctx, asp_key);
    }

    // Special tokens
    int64_t key;
    key = gguf_find_key(ctx, "tokenizer.ggml.bos_token_id");
    if (key >= 0) bos_id_ = (int)gguf_get_val_u32(ctx, key);
    key = gguf_find_key(ctx, "tokenizer.ggml.eos_token_id");
    if (key >= 0) eos_id_ = (int)gguf_get_val_u32(ctx, key);
    key = gguf_find_key(ctx, "tokenizer.ggml.add_bos_token");
    if (key >= 0) add_bos_ = gguf_get_val_bool(ctx, key);

    gguf_free(ctx);

    fprintf(stderr, "Tokenizer: kind=%s, %zu tokens, bos=%d, eos=%d\n",
            kind_ == Kind::BPE_BYTE ? "BPE_BYTE" : "SPM",
            n_vocab, bos_id_, eos_id_);
    return true;
}

// ===== BPE path =====

std::vector<std::string> Tokenizer::pre_tokenize_bpe(const std::string& text) {
    std::vector<std::string> pieces;
    if (text.empty()) return pieces;
    size_t start = 0;
    for (size_t i = 1; i < text.size(); i++) {
        if (text[i] == ' ' || text[i] == '\n' || text[i] == '\r' || text[i] == '\t') {
            pieces.push_back(text.substr(start, i - start));
            start = i;
        }
    }
    pieces.push_back(text.substr(start));
    return pieces;
}

std::vector<std::string> Tokenizer::bpe_merge(const std::string& piece) const {
    auto tokens = utf8_chars(piece);
    if (tokens.size() < 2) return tokens;
    while (tokens.size() >= 2) {
        int best_rank = INT_MAX;
        int best_pos  = -1;
        for (size_t i = 0; i + 1 < tokens.size(); i++) {
            auto it = bpe_ranks_.find(tokens[i] + " " + tokens[i + 1]);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos  = (int)i;
            }
        }
        if (best_pos < 0) break;
        tokens[best_pos] = tokens[best_pos] + tokens[best_pos + 1];
        tokens.erase(tokens.begin() + best_pos + 1);
    }
    return tokens;
}

std::vector<int> Tokenizer::encode_bpe(const std::string& text, bool add_bos) const {
    std::vector<int> ids;
    if (add_bos && add_bos_ && bos_id_ >= 0) ids.push_back(bos_id_);

    for (auto& piece : pre_tokenize_bpe(text)) {
        std::string unicode_piece;
        for (unsigned char c : piece) unicode_piece += byte_to_unicode_[c];
        for (auto& tok : bpe_merge(unicode_piece)) {
            auto it = token_to_id_.find(tok);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
            } else {
                for (auto& ch : utf8_chars(tok)) {
                    auto it2 = token_to_id_.find(ch);
                    if (it2 != token_to_id_.end()) ids.push_back(it2->second);
                }
            }
        }
    }
    return ids;
}

std::string Tokenizer::decode_bpe(int token_id) const {
    if (token_id < 0 || token_id >= (int)id_to_token_.size()) return "";
    const std::string& token = id_to_token_[token_id];
    std::string result;
    for (auto& ch : utf8_chars(token)) {
        auto it = unicode_to_byte_.find(ch);
        if (it != unicode_to_byte_.end()) result += (char)it->second;
        else                              result += ch;  // special tokens etc.
    }
    return result;
}

std::vector<int> Tokenizer::apply_chat_template_llama(
        const std::string& user_message) const {
    int start_header = token_id("<|start_header_id|>");
    int end_header   = token_id("<|end_header_id|>");
    int eot          = token_id("<|eot_id|>");
    if (start_header < 0 || end_header < 0 || eot < 0) return {};

    std::vector<int> ids;
    ids.push_back(bos_id_);

    // system
    ids.push_back(start_header);
    auto sys_label = encode_bpe("system", false);
    ids.insert(ids.end(), sys_label.begin(), sys_label.end());
    ids.push_back(end_header);
    auto sys_body = encode_bpe("\n\nYou are a helpful assistant.", false);
    ids.insert(ids.end(), sys_body.begin(), sys_body.end());
    ids.push_back(eot);

    // user
    ids.push_back(start_header);
    auto usr_label = encode_bpe("user", false);
    ids.insert(ids.end(), usr_label.begin(), usr_label.end());
    ids.push_back(end_header);
    auto usr_body = encode_bpe("\n\n" + user_message, false);
    ids.insert(ids.end(), usr_body.begin(), usr_body.end());
    ids.push_back(eot);

    // assistant (model generation starts here)
    ids.push_back(start_header);
    auto asst_label = encode_bpe("assistant", false);
    ids.insert(ids.end(), asst_label.begin(), asst_label.end());
    ids.push_back(end_header);
    auto asst_prefix = encode_bpe("\n\n", false);
    ids.insert(ids.end(), asst_prefix.begin(), asst_prefix.end());
    return ids;
}

// ===== SPM path (SentencePiece Unigram) =====

// U+2581 "LOWER ONE EIGHTH BLOCK" in UTF-8: 0xE2 0x96 0x81
static constexpr const char* kSpmSpace = "\xE2\x96\x81";

std::string Tokenizer::escape_whitespace_spm(const std::string& text) {
    std::string out;
    out.reserve(text.size() + text.size() / 4);
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == ' ') out.append(kSpmSpace);
        else                out.push_back(text[i]);
    }
    return out;
}

// Priority-queue bigram merge over the Unigram scores. Mirrors llama.cpp's
// llm_tokenizer_spm_session::tokenize. Byte fallback emits <0xHH> tokens.
std::vector<int> Tokenizer::spm_tokenize(const std::string& text) const {
    // Symbol = contiguous slice of `text` (char indices). We merge adjacent
    // symbols when their concatenation is a known vocab token, choosing the
    // highest-score merge first.
    struct Symbol {
        int    start;   // byte offset in text
        int    len;     // 0 once merged away
        int    prev;
        int    next;
    };
    struct Bigram {
        int   left;
        int   right;
        float score;
        int   size;   // concat byte length at time of insertion
    };
    struct BigramCmp {
        bool operator()(const Bigram& a, const Bigram& b) const {
            // Higher score first; tie-break by smaller left index (earlier position).
            if (a.score != b.score) return a.score < b.score;
            return a.left > b.left;
        }
    };

    std::vector<Symbol> symbols;
    {
        size_t offs = 0;
        int    idx  = 0;
        while (offs < text.size()) {
            unsigned char c = (unsigned char)text[offs];
            int len;
            if      ((c & 0x80) == 0x00) len = 1;
            else if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            else                         len = 1;
            if (offs + (size_t)len > text.size()) len = (int)(text.size() - offs);

            Symbol s;
            s.start = (int)offs;
            s.len   = len;
            s.prev  = idx - 1;
            s.next  = (offs + len == text.size()) ? -1 : idx + 1;
            symbols.push_back(s);
            offs += len;
            idx++;
        }
    }

    std::priority_queue<Bigram, std::vector<Bigram>, BigramCmp> work;
    auto try_add = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        std::string concat(
            text.data() + symbols[left].start,
            (size_t)(symbols[right].start - symbols[left].start + symbols[right].len));
        auto it = token_to_id_.find(concat);
        if (it == token_to_id_.end()) return;
        int tid = it->second;
        if (tid < 0 || tid >= (int)spm_scores_.size()) return;
        work.push({ left, right, spm_scores_[tid], (int)concat.size() });
    };

    for (int i = 1; i < (int)symbols.size(); i++) try_add(i - 1, i);

    while (!work.empty()) {
        Bigram b = work.top(); work.pop();
        Symbol& L = symbols[b.left];
        Symbol& R = symbols[b.right];
        if (L.len == 0 || R.len == 0 || L.len + R.len != b.size) continue;  // stale

        L.len += R.len;
        R.len  = 0;
        L.next = R.next;
        if (R.next >= 0) symbols[R.next].prev = b.left;

        try_add(L.prev, b.left);
        try_add(b.left, L.next);
    }

    std::vector<int> output;
    for (int i = 0; i != -1; i = symbols[i].next) {
        const Symbol& s = symbols[i];
        std::string piece(text.data() + s.start, (size_t)s.len);
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
            output.push_back(it->second);
            continue;
        }
        // Byte fallback: emit "<0xHH>" per byte.
        for (int j = 0; j < s.len; j++) {
            char buf[8];
            snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned char)text[s.start + j]);
            auto it2 = token_to_id_.find(buf);
            if (it2 != token_to_id_.end()) output.push_back(it2->second);
            // else silently drop — vocab without byte tokens has no fallback
        }
    }
    return output;
}

std::vector<int> Tokenizer::encode_spm(const std::string& text, bool add_bos) const {
    std::vector<int> ids;
    if (add_bos && add_bos_ && bos_id_ >= 0) ids.push_back(bos_id_);

    std::string prepared;
    if (add_space_prefix_) prepared.push_back(' ');
    prepared += text;
    prepared = escape_whitespace_spm(prepared);

    auto toks = spm_tokenize(prepared);
    ids.insert(ids.end(), toks.begin(), toks.end());
    return ids;
}

std::string Tokenizer::decode_spm(int token_id) const {
    if (token_id < 0 || token_id >= (int)id_to_token_.size()) return "";
    const std::string& token = id_to_token_[token_id];

    // Byte token: "<0xHH>" -> single raw byte
    if (token.size() == 6 && token[0] == '<' && token[1] == '0' && token[2] == 'x'
            && token[5] == '>') {
        char hex[3] = { token[3], token[4], '\0' };
        return std::string(1, (char)std::strtol(hex, nullptr, 16));
    }

    // Normal token: replace every U+2581 with a literal space.
    std::string out;
    out.reserve(token.size());
    for (size_t i = 0; i < token.size(); ) {
        if (i + 3 <= token.size()
                && (unsigned char)token[i]   == 0xE2
                && (unsigned char)token[i+1] == 0x96
                && (unsigned char)token[i+2] == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(token[i]);
            i++;
        }
    }
    return out;
}

std::vector<int> Tokenizer::apply_chat_template_gemma(
        const std::string& user_message) const {
    int sot = token_id("<start_of_turn>");
    int eot = token_id("<end_of_turn>");
    if (sot < 0 || eot < 0) return {};

    std::vector<int> ids;
    if (bos_id_ >= 0) ids.push_back(bos_id_);

    // user turn: <start_of_turn>user\n{msg}<end_of_turn>\n
    ids.push_back(sot);
    auto role_user = encode_spm("user\n", false);
    ids.insert(ids.end(), role_user.begin(), role_user.end());
    auto body = encode_spm(user_message, false);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.push_back(eot);
    auto newline = encode_spm("\n", false);
    ids.insert(ids.end(), newline.begin(), newline.end());

    // model turn prefix: <start_of_turn>model\n
    ids.push_back(sot);
    auto role_model = encode_spm("model\n", false);
    ids.insert(ids.end(), role_model.begin(), role_model.end());
    return ids;
}

std::vector<int> Tokenizer::apply_chat_template_gemma4(
        const std::string& user_message) const {
    // Gemma 4 chat template (verified by rendering the GGUF jinja):
    //   <bos><|turn>user\n{msg}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>
    // The trailing thought-channel block primes the model's "thinking" phase;
    // without it (raw prompt) IT inference collapses to repetitive filler.
    // The caller has already confirmed chat-template support via
    // has_chat_template(), so a missing token here indicates a corrupted or
    // partial GGUF — complain loudly instead of silently returning an empty
    // prompt that would produce garbage inference.
    int sot    = token_id("<|turn>");
    int eot    = token_id("<turn|>");
    int ch_o   = token_id("<|channel>");
    int ch_c   = token_id("<channel|>");
    if (sot < 0 || eot < 0 || ch_o < 0 || ch_c < 0) {
        fprintf(stderr,
                "ERROR: Gemma 4 chat template requires <|turn> <turn|> "
                "<|channel> <channel|> but got ids %d %d %d %d\n",
                sot, eot, ch_o, ch_c);
        return {};
    }

    std::vector<int> ids;
    if (bos_id_ >= 0) ids.push_back(bos_id_);

    // user turn
    ids.push_back(sot);
    auto role_user = encode_spm("user\n", false);
    ids.insert(ids.end(), role_user.begin(), role_user.end());
    auto body = encode_spm(user_message, false);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.push_back(eot);
    auto newline = encode_spm("\n", false);
    ids.insert(ids.end(), newline.begin(), newline.end());

    // model turn prefix with opened thought channel
    ids.push_back(sot);
    auto role_model = encode_spm("model\n", false);
    ids.insert(ids.end(), role_model.begin(), role_model.end());
    ids.push_back(ch_o);
    auto thought_role = encode_spm("thought\n", false);
    ids.insert(ids.end(), thought_role.begin(), thought_role.end());
    ids.push_back(ch_c);
    return ids;
}

// ===== Dispatch =====

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos) const {
    return kind_ == Kind::BPE_BYTE
        ? encode_bpe(text, add_bos)
        : encode_spm(text, add_bos);
}

std::string Tokenizer::decode(const std::vector<int>& tokens) const {
    std::string result;
    for (int id : tokens) result += decode(id);
    return result;
}

std::string Tokenizer::decode(int token_id) const {
    return kind_ == Kind::BPE_BYTE ? decode_bpe(token_id) : decode_spm(token_id);
}

int Tokenizer::token_id(const std::string& token_str) const {
    auto it = token_to_id_.find(token_str);
    return (it != token_to_id_.end()) ? it->second : -1;
}

int Tokenizer::eot_id() const {
    // Gemma 4 uses <turn|> as its turn terminator; check it before falling back
    // to older Gemma / Llama 3 markers.
    int gemma4 = token_id("<turn|>");
    if (gemma4 >= 0) return gemma4;
    int gemma = token_id("<end_of_turn>");
    if (gemma >= 0) return gemma;
    int llama3 = token_id("<|eot_id|>");
    if (llama3 >= 0) return llama3;
    return eos_id_;
}

bool Tokenizer::has_chat_template() const {
    // Gate on the FULL marker set each dispatch path needs so that a partial
    // vocabulary (e.g. <|turn> present but <turn|> missing) doesn't advertise
    // chat-template support the builder can't actually fulfil.
    const bool gemma4 = token_to_id_.count("<|turn>")    > 0
                     && token_to_id_.count("<turn|>")    > 0
                     && token_to_id_.count("<|channel>") > 0
                     && token_to_id_.count("<channel|>") > 0;
    const bool gemma3 = token_to_id_.count("<start_of_turn>") > 0
                     && token_to_id_.count("<end_of_turn>")   > 0;
    const bool llama3 = token_to_id_.count("<|start_header_id|>") > 0
                     && token_to_id_.count("<|end_header_id|>")   > 0
                     && token_to_id_.count("<|eot_id|>")          > 0;
    return gemma4 || gemma3 || llama3;
}

std::vector<int> Tokenizer::apply_chat_template(const std::string& user_message) const {
    if (token_to_id_.count("<|turn>")             > 0) return apply_chat_template_gemma4(user_message);
    if (token_to_id_.count("<start_of_turn>")     > 0) return apply_chat_template_gemma(user_message);
    if (token_to_id_.count("<|start_header_id|>") > 0) return apply_chat_template_llama(user_message);
    return {};
}

} // namespace edgemoe
