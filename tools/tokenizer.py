"""The reference BPE tokenizer, read back from the model's `tokenizer/` directory.

The GGUF metadata carries the whole tokenizer (model, tokens, merges, token types, pre-tokenizer, chat template), so
no weights are needed. Two models:

  gpt2               byte-level BPE: a piece starts as its bytes. Any byte maps to a printable character, so there is
                     no UNK token, and `decode(encode(s)) == s` is the check that catches byte-offset, merge-order and
                     pre-tokenizer mistakes.
  sentencepiece_bpe  Hugging Face's BPE with byte fallback behind a normalizer that writes a space as U+2581 (the
                     SentencePiece style): no pre-tokenizer, a piece starts as its characters, a character outside the
                     vocabulary as its byte tokens (<0xXX>, type 6). The pack spells every other token as the bytes of
                     the text it stands for (U+2581 a space), as a byte-level vocabulary is spelled, so the byte texts
                     of the two models are read alike. U+2581 in the text is a space; decoding follows the
                     Hugging Face decoder (a run of byte tokens that is no UTF-8 is one U+FFFD per token).
"""
from __future__ import annotations

import json
import pathlib
import sys

import regex

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: bytes 33..126, 161..172, 174..255 map to themselves, the other 68 are shifted to
    256+n in order; a wrong order is invisible in the ids."""
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35. Unlike the QWEN3 pattern it
# keeps `\p{M}` in the letter class and out of the punctuation class; without that a combining mark is swallowed into
# the next punctuation run. Round trips cannot see the difference; only an oracle comparison can.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The `joyai-llm` pre-tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM): the regexes apply in turn, each one
# splitting the pieces the previous left; text a regex does not match stays a piece for the next.
JOYAI_PATTERNS = [
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
]
# `hy_v4` (Hy4-flash) is the same three regexes (LLAMA_VOCAB_PRE_TYPE_HY_V4 shares the JOYAI_LLM case).
# `inkling2` (Inkling 2): OpenAI's o200k split, the one regex of the checkpoint's tokenizer.json (llama.cpp maps it to
# LLAMA_VOCAB_PRE_TYPE_GPT4O).
INKLING2_PATTERNS = [
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
]
PRE_PATTERNS = {"joyai-llm": JOYAI_PATTERNS, "hy_v4": JOYAI_PATTERNS, "inkling2": INKLING2_PATTERNS}
PRE_SOURCES = {"joyai-llm": "JOYAI_LLM", "hy_v4": "HY_V4", "inkling2": "GPT4O"}
# pre-tokenizers whose checkpoint sets Hugging Face BPE's ignore_merges: a piece that is a vocabulary entry is that token
# (llama.cpp sets ignore_merges for the same pre-types)
IGNORE_MERGES = {"inkling2"}
BYTE_LEVEL, SENTENCEPIECE_BPE = "gpt2", "sentencepiece_bpe"
MODELS = (BYTE_LEVEL, SENTENCEPIECE_BPE)
METASPACE = "▁"
BYTE_TYPE = 6


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None, model: str = BYTE_LEVEL):
        if model not in MODELS:
            raise ValueError("unknown tokenizer model %r" % model)
        self.tokens = tokens
        self.pre = pre
        self.model = model
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # merges as (left, right) -> rank; a non-total order or an unknown token would silently change ids, so check
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if model == BYTE_LEVEL and (parts[0] not in self.ids or parts[1] not in self.ids):
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        if model == SENTENCEPIECE_BPE:
            self._init_sentencepiece()
        # the SentencePiece-style BPE has no pre-tokenizer: the text between two literals is one piece
        patterns = [] if model == SENTENCEPIECE_BPE else PRE_PATTERNS.get(pre, [QWEN35_PATTERN])
        self._res = [regex.compile(p) for p in patterns]
        self.ignore_merges = pre in IGNORE_MERGES

        # Literals matched directly instead of through BPE (GGUF token types):
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, ...) always matches, with or without parse_special;
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, ...) matches only when parse_special is set.
        # This mirrors llama.cpp; treating them alike changes chat prompts.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        # longest literal first so `<|im_end|>` cannot match a shorter prefix; regex.escape for metacharacters
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    def _init_sentencepiece(self) -> None:
        """The SentencePiece-style tables: each id's bytes, the single-character entries a piece starts from, the byte
        tokens, and the merges as id pairs -> (rank, id made), found by the bytes of their parts."""
        types = self.token_types or [1] * len(self.tokens)
        self._raw = []
        self.byte_ids = [-1] * 256
        by_raw: dict[bytes, int] = {}
        for i, (tok, ty) in enumerate(zip(self.tokens, types)):
            if ty in (3, 4):
                raw = tok.encode("utf-8")
            elif ty == BYTE_TYPE:
                raw = bytes([int(tok[3:5], 16)])
                self.byte_ids[raw[0]] = i
            elif ty == 5:
                raw = b""
            else:
                raw = bytes(UNICODE_TO_BYTE[c] for c in tok)
            self._raw.append(raw)
            if ty not in (5, BYTE_TYPE):
                by_raw.setdefault(raw, i)
        if min(self.byte_ids) < 0:
            raise ValueError("a byte-fallback vocabulary without all 256 byte tokens")
        self.char_ids = {}
        for raw, i in by_raw.items():
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(text) == 1:
                self.char_ids[text] = i
        self.id_merges: dict[tuple[int, int], tuple[int, int]] = {}
        for (left, right), rank in self.ranks.items():
            lr, rr = (bytes(UNICODE_TO_BYTE[c] for c in s) for s in (left, right))
            ids = by_raw.get(lr), by_raw.get(rr), by_raw.get(lr + rr)
            if None in ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (rank, left + " " + right))
            self.id_merges[(ids[0], ids[1])] = (rank, ids[2])

    def _sentencepiece_ids(self, piece: str) -> list[int]:
        """A piece's ids: its characters (a character outside the vocabulary as its byte tokens), merged by lowest rank
        first, the leftmost pair on a tie."""
        ids = []
        for ch in piece:
            i = self.char_ids.get(ch)
            if i is not None:
                ids.append(i)
            else:
                ids.extend(self.byte_ids[b] for b in ch.encode("utf-8", errors="surrogatepass"))
        return self._merge_ids(ids)

    def _merge_ids(self, ids: list[int]) -> list[int]:
        """The id merge loop in O(n log n): a linked list of symbols and a heap of (rank, position); stale pairs are
        skipped."""
        import heapq
        n = len(ids)
        sym = list(ids)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        merges = self.id_merges
        heap = [(m[0], i, sym[i], sym[i + 1]) for i in range(n - 1) if (m := merges.get((sym[i], sym[i + 1])))]
        heapq.heapify(heap)
        while heap:
            _, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if sym[i] != left or j < 0 or sym[j] != right:
                continue
            sym[i] = merges[(left, right)][1]
            sym[j] = None
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                m = merges.get((sym[i], sym[k]))
                if m:
                    heapq.heappush(heap, (m[0], i, sym[i], sym[k]))
            p = prv[i]
            if p >= 0:
                m = merges.get((sym[p], sym[i]))
                if m:
                    heapq.heappush(heap, (m[0], p, sym[p], sym[i]))
        return [s for s in sym if s is not None]

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        return cls.from_metadata(_gguf_metadata(path))

    @classmethod
    def from_metadata(cls, md: dict) -> "Tokenizer":
        """From GGUF tokenizer metadata (`tokenizer.ggml.*`), as a GGUF file or a converter carries it."""
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model not in MODELS:
            raise ValueError("expected a BPE tokenizer (model %s), got %r" % (" or ".join(map(repr, MODELS)), model))
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   md.get("tokenizer.ggml.pre", "qwen35"), special, model)

    @classmethod
    def from_pack_files(cls, files: dict[str, bytes]) -> "Tokenizer":
        """From the pack's tokenizer/ files by name (vocab.json, merges.txt, token_type.json, tokenizer.json)."""
        vocab = json.loads(files["vocab.json"].decode("utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        cfg = json.loads(files["tokenizer.json"].decode("utf-8")) if "tokenizer.json" in files else {}
        return cls(tokens, files["merges.txt"].decode("utf-8").split("\n"), json.loads(files["token_type.json"]),
                   pre=cfg.get("pre", "qwen35"), model=cfg.get("model", BYTE_LEVEL))

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by lowest rank first, not left to right; long words go to _bpe_heap."""
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        ranks_get = self.ranks.get      # read once: the scan below works on a local, not on `self` per symbol pair
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # longer words use the heap

    def _bpe_heap(self, word: str) -> list[str]:
        """_bpe's result in O(n log n): a linked list of symbols and a heap of ranked pairs keyed (rank, position);
        stale pairs are skipped."""
        import heapq
        parts = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue                                # stale: a symbol has merged since
            parts[i] = left + right
            parts[j] = None                             # j merged into i
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s in parts if s is not None]

    PIECE_CACHE_MAX = 200_000    # pre-tokenizer pieces remembered; bounds the memo's memory
    PIECE_MEMO_MAX_CHARS = 64    # sentencepiece_bpe: the longest piece remembered

    def _split(self, text: str) -> list[str]:
        if not self._res:                       # no pre-tokenizer: the text is one piece
            return [text] if text else []
        if len(self._res) == 1:
            return self._res[0].findall(text)
        pieces = [text]
        for rx in self._res:
            nxt = []
            for p in pieces:
                pos = 0
                for m in rx.finditer(p):
                    if m.start() > pos:
                        nxt.append(p[pos:m.start()])
                    if m.end() > m.start():
                        nxt.append(m.group(0))
                    pos = m.end()
                if pos < len(p):
                    nxt.append(p[pos:])
            pieces = nxt
        return pieces

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again. Same ids as running _bpe each time. Idea from Strata f346dc6 (MIT).
        cache = self.__dict__.setdefault("_piece_ids", {})
        for piece in self._split(text):
            got = cache.get(piece)
            if got is None and self.model == SENTENCEPIECE_BPE:   # a piece is all the text between two literals:
                got = self._sentencepiece_ids(piece)                # only short ones are worth remembering
                if len(cache) < self.PIECE_CACHE_MAX and len(piece) <= self.PIECE_MEMO_MAX_CHARS:
                    cache[piece] = got
            elif got is None:
                mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                got = []
                whole = self.ids.get(mapped) if self.ignore_merges else None
                if whole is not None and mapped not in self.special_tokens:
                    got.append(whole)
                for tok in self._bpe(mapped) if not got else ():
                    i = self.ids.get(tok)
                    if i is None:
                        raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                    got.append(i)
                if len(cache) < self.PIECE_CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(self, text: str, pat, plain=()) -> list[int]:
        """Encode `text`, emitting literal `pat` matches as single tokens and BPE-ing the rest. The split is on raw
        text; matches inside `plain` spans are left to the text around them."""
        if pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        for m in pat.finditer(text):
            if plain and any(a <= m.start() < b for a, b in plain):
                continue
            if m.start() > pos:
                out.extend(self._encode_plain(text[pos:m.start()]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`. `parse_special` governs only type-3 CONTROL literals; type-4 USER_DEFINED ones always match.
        `plain`: (start, end) spans that stay ordinary text even where they spell a literal."""
        if self.model == SENTENCEPIECE_BPE:     # the normalizer: U+2581 is a space (one character for another)
            text = text.replace(METASPACE, " ")
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        if self.model == SENTENCEPIECE_BPE:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            return self._raw[i]
        cache = self.__dict__.setdefault("_bytes_cache", {})
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    if self.special_tokens.get(self.tokens[i]) == i:    # a special's text is the literal itself
                        raw = bytearray(self.tokens[i].encode("utf-8"))
                        break
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        if self.model == SENTENCEPIECE_BPE:
            return self._decode_byte_fallback(ids)
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)

    def _decode_byte_fallback(self, ids: list[int]) -> str:
        """Hugging Face's ByteFallback and Fuse decoders: a run of byte tokens is its UTF-8 text, or one U+FFFD per
        token when it is not UTF-8; every other token is its text."""
        out, run = [], bytearray()
        types = self.token_types

        def flush():
            try:
                out.append(run.decode("utf-8"))
            except UnicodeDecodeError:
                out.append("\ufffd" * len(run))
            run.clear()
        for i in ids:
            if types[i] == BYTE_TYPE:
                run += self.token_bytes(i)
                continue
            if run:
                flush()
            out.append(self.token_bytes(i).decode("utf-8", errors="replace"))
        if run:
            flush()
        return "".join(out)


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def _gguf_metadata(path) -> dict:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    return GGUFFile(pathlib.Path(path)).metadata


def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    return extract_metadata(_gguf_metadata(gguf_path), out_dir)


def extract_metadata(md: dict, out_dir) -> dict:
    """`extract` from GGUF tokenizer metadata held in a dict."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_metadata(md)
    cfg = {
        "model": tk.model,
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        # shipped rather than re-derived by readers, so a port cannot lose the `\p{M}` classes
    }
    if tk.model == SENTENCEPIECE_BPE:
        pass                                    # no pre-tokenizer: the text between literals is one piece
    elif tk.pre in PRE_PATTERNS:
        cfg["pre_patterns"] = PRE_PATTERNS[tk.pre]
        cfg["pre_pattern_source"] = ("llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_%s), applied in order"
                                     % PRE_SOURCES[tk.pre])
    else:
        cfg["pre_pattern"] = QWEN35_PATTERN
        cfg["pre_pattern_source"] = "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)"
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in
                                              sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8",
                                    newline="\n")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8",
                                        newline="\n")
    # fine-tunes change the chat template, so the model's own is shipped
    tpl = md.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
