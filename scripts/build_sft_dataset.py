"""Generate the SFT dataset from the Civil Code corpus.

    uv run --extra retrieval python scripts/build_sft_dataset.py \
        --teacher-model gpt-4.1-mini --pairs-per-article 4

Needs OPENAI_API_KEY (and optionally OPENAI_BASE_URL for any compatible
endpoint). Teacher pairs are cached in data/teacher_pairs.jsonl, so a rerun
only calls the teacher for articles it has not seen yet.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from openai import OpenAI

from civil_code_llm.corpus import DEFAULT_CHUNKS_PATH, Article, load_articles
from civil_code_llm.dataset import QAPair, build_examples, split_by_article
from civil_code_llm.teacher import generate_pairs

EVAL_CASES = Path("data/eval_cases.json")


def heldout_articles() -> set[int]:
    cases = json.loads(EVAL_CASES.read_text(encoding="utf-8"))
    return {n for case in cases for n in case["expected_articles"]}


def load_cache(path: Path, by_number: dict[int, Article]) -> list[QAPair]:
    if not path.exists():
        return []
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pairs.append(QAPair(row["question"], row["answer"], by_number[row["article_number"]]))
    return pairs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--teacher-model", default="gpt-4.1-mini")
    parser.add_argument("--pairs-per-article", type=int, default=4)
    parser.add_argument("--max-articles", type=int, default=None, help="limit for a quick dry run")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--abstention-ratio", type=float, default=0.2)
    parser.add_argument("--no-hard-negatives", action="store_true", help="skip FAISS, use random distractors")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    articles = load_articles(args.chunks)
    by_number = {a.article_number: a for a in articles}
    holdout = heldout_articles()
    pool = [a for a in articles if a.article_number not in holdout]
    print(f"{len(articles)} articles, {len(holdout)} held out for evaluation: {sorted(holdout)}")

    targets = [a for a in pool if a.text_ar or a.text_en]
    if args.max_articles:
        targets = random.Random(args.seed).sample(targets, min(args.max_articles, len(targets)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "teacher_pairs.jsonl"
    pairs = load_cache(cache_path, by_number)
    done = {p.article.article_number for p in pairs}

    client = OpenAI()
    with cache_path.open("a", encoding="utf-8") as cache:
        for i, article in enumerate(targets, 1):
            if article.article_number in done:
                continue
            new_pairs = generate_pairs(client, args.teacher_model, article, args.pairs_per_article)
            for p in new_pairs:
                cache.write(
                    json.dumps(
                        {
                            "article_number": article.article_number,
                            "question": p.question,
                            "answer": p.answer,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            pairs.extend(new_pairs)
            if i % 25 == 0:
                print(f"  {i}/{len(targets)} articles, {len(pairs)} valid pairs")

    pairs = [p for p in pairs if p.article.article_number not in holdout]
    train_pairs, val_pairs = split_by_article(pairs, args.val_fraction, args.seed)

    hard_negatives = None
    if not args.no_hard_negatives:
        from civil_code_llm.retrieval import Retriever

        retriever = Retriever(chunks_path=args.chunks)

        def hard_negatives(question: str, gold: Article) -> list[Article]:
            return [a for a in retriever.hard_negatives(question, gold) if a.article_number not in holdout]

    common = {"abstention_ratio": args.abstention_ratio, "hard_negatives": hard_negatives, "seed": args.seed}
    train = build_examples(train_pairs, pool, **common)
    val = build_examples(val_pairs, pool, **common)
    write_jsonl(args.out_dir / "sft_train.jsonl", train)
    write_jsonl(args.out_dir / "sft_val.jsonl", val)

    stats = {
        "teacher_model": args.teacher_model,
        "valid_pairs": len(pairs),
        "train_examples": len(train),
        "val_examples": len(val),
        "heldout_articles": sorted(holdout),
    }
    (args.out_dir / "sft_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
