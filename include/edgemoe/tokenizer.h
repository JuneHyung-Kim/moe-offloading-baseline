#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace edgemoe {

class Tokenizer {
public:
    // GGUF `tokenizer.ggml.model` value determines which algorithm to use:
    //   "gpt2"  -> BPE_BYTE (Llama 3, GPT-2 style byte-level BPE)
    //   "llama" -> SPM      (Gemma / Mistral / Llama 2 SentencePiece-Unigram)
    // Any other value is rejected at load time (no silent fallback).
    enum class Kind { BPE_BYTE, SPM };

    bool load_from_gguf(const std::string& path);

    std::vector<int> encode(const std::string& text, bool add_bos = true) const;
    std::string decode(const std::vector<int>& tokens) const;
    std::string decode(int token_id) const;

    // Look up a special token by its exact string (e.g. "<|start_header_id|>",
    // "<start_of_turn>").
    int token_id(const std::string& token_str) const;

    // Build chat-templated prompt; empty vector when the model has no
    // recognisable chat-template markers.
    std::vector<int> apply_chat_template(const std::string& user_message) const;
    bool has_chat_template() const;

    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }

    // Stop token to use when generating with apply_chat_template().
    // Llama 3 chat / Gemma chat / etc. each have a turn-end token that differs
    // from the model's nominal eos_id (Gemma: <end_of_turn> = 106 vs <eos> = 1).
    // Falls back to eos_id() if no chat-specific token is present.
    int eot_id() const;

    int vocab_size() const { return (int)id_to_token_.size(); }
    Kind kind() const { return kind_; }

private:
    // Shared helpers -------------------------------------------------------
    static std::vector<std::string> utf8_chars(const std::string& s);

    // BPE (GPT-2 byte-level) -----------------------------------------------
    void build_byte_unicode_map();
    static std::vector<std::string> pre_tokenize_bpe(const std::string& text);
    std::vector<std::string> bpe_merge(const std::string& piece) const;
    std::vector<int> encode_bpe(const std::string& text, bool add_bos) const;
    std::string decode_bpe(int token_id) const;
    std::vector<int> apply_chat_template_llama(const std::string& user_message) const;

    // SPM (SentencePiece Unigram, llama-family GGUF convention) ------------
    // Replace spaces with U+2581 "▁" as SentencePiece does.
    static std::string escape_whitespace_spm(const std::string& text);
    // Priority-queue bigram merge over the vocab+scores table. Falls back to
    // per-byte <0xHH> tokens when a symbol is not in the vocab.
    std::vector<int> spm_tokenize(const std::string& text) const;
    std::vector<int> encode_spm(const std::string& text, bool add_bos) const;
    std::string decode_spm(int token_id) const;
    std::vector<int> apply_chat_template_gemma(const std::string& user_message) const;
    std::vector<int> apply_chat_template_gemma4(const std::string& user_message) const;

    // Shared state ---------------------------------------------------------
    Kind kind_ = Kind::BPE_BYTE;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> token_to_id_;

    int bos_id_ = -1;
    int eos_id_ = -1;
    bool add_bos_ = true;

    // BPE-only -------------------------------------------------------------
    std::unordered_map<std::string, int> bpe_ranks_;   // "tok_a tok_b" -> rank
    std::string                          byte_to_unicode_[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    // SPM-only -------------------------------------------------------------
    std::vector<float> spm_scores_;     // per-token, size == vocab_size
    std::vector<int>   spm_token_type_; // per-token, GGUF tokenizer.ggml.token_type
    bool add_space_prefix_ = false;
};

} // namespace edgemoe
