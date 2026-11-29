"""Expected SentencePiece tokens for the Kotlin tokenizer's tests (kotlin/core text/SentencePiece.kt).

Trains a tiny BPE model with Google's sentencepiece, set up like Gemma's
(BPE, byte fallback, no normalization, no dummy prefix, digits split,
whitespace-only pieces, user-defined pieces), and writes it with the ids
sentencepiece gives for a set of texts:

    core/src/test/resources/spm/tiny.model, tiny.json

With GEMMA_SPM=<path to Gemma's sentencepiece.model>, also writes the ids for
Gemma's real tokenizer to core/build/spm-gemma.json (not in the repo: the model
can't be shared), which SentencePieceTest then checks too.

    pip install sentencepiece && python kotlin/scripts/make_spm_golden.py
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "core/src/test/resources/spm"

TEXTS = [
    "", "a", "Hello world", "My sister Anna recommended Hotel Granvia in Kyoto.",
    "task: search result | query: Which hotel did my sister recommend?",
    "title: none | text: I live in Tokyo, which is in the USA.",
    "  two  spaces   three\nnew line\ttab", "12345 and 3.14 and 2026-11-29",
    "Zürich, José Müller, Café Ørsted", "東京タワー と 大阪", "प्रमोद ने कहा", "emoji 🙂👍🏽 ok",
    "<mask> and [multimodal] stay whole, <start_of_turn>user", "C++ and C# and é combining",
    "UPPER lower MiXeD", "don't won't it's", "a" * 300, "end with space ",
]

CORPUS = """My sister Anna recommended Hotel Granvia in Kyoto. Which hotel did my sister recommend?
I live in Tokyo, which is in the USA. Correction: Tokyo is in Japan, not the USA.
I work at Acme as an engineer. Big news: I left Acme last week and joined Google.
The Kyoto National Museum is near Sanjusangendo temple. What is near the museum?
task: search result | query: title: none | text: hello world, how are you today?
Zürich and Munich are cities. Numbers like 2024 and 3.14 appear sometimes.
"""


def golden(sp: spm.SentencePieceProcessor) -> list[list]:
    return [[t, sp.encode(t)] for t in TEXTS]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(CORPUS.splitlines() * 20), model_writer=model, model_type="bpe", vocab_size=400,
        byte_fallback=True, normalization_rule_name="identity", add_dummy_prefix=False, split_digits=True,
        allow_whitespace_only_pieces=True, remove_extra_whitespaces=False,
        user_defined_symbols=["<mask>", "[multimodal]", "<start_of_turn>", "<end_of_turn>"],
        bos_id=2, eos_id=1, pad_id=0, unk_id=3, character_coverage=1.0, max_sentencepiece_length=16,
        minloglevel=2,
    )
    (OUT / "tiny.model").write_bytes(model.getvalue())
    sp = spm.SentencePieceProcessor(model_proto=model.getvalue())
    (OUT / "tiny.json").write_text(json.dumps(golden(sp), ensure_ascii=False, indent=0) + "\n")
    print(f"wrote {OUT}/tiny.model ({len(model.getvalue())} bytes) and tiny.json ({len(TEXTS)} texts)")
    gemma = os.getenv("GEMMA_SPM")
    if gemma:
        sp = spm.SentencePieceProcessor(model_file=gemma)
        target = ROOT / "core/build/spm-gemma.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"model": str(Path(gemma).resolve()), "cases": golden(sp)}, ensure_ascii=False) + "\n")
        print(f"wrote {target} (Gemma's tokenizer)")


if __name__ == "__main__":
    main()
