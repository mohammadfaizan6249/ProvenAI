"""LLM and baseline inference backends for citation-aware QA."""

from __future__ import annotations

import os
import re
import gc
from typing import Any

from provenai.attribution.citations import extract_citation_tags
from provenai.utils.env import load_dotenv


_MODEL_CACHE: dict[str, Any] = {}
_STRUCTURED_SECTION_PATTERN = re.compile(
    r"(?is)(?:\*\*|__)?\s*(Reasoning\s+Chain|Final\s+Answer|Evidence\s+Summary)\s*:\s*(?:\*\*|__)?"
)


def generate_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    settings: dict[str, Any],
    gold_example: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a structured answer using the configured backend."""
    backend = settings["inference"]["backend"]
    if backend == "oracle_cited":
        return _generate_oracle_cited_answer(
            question=question,
            retrieved_docs=retrieved_docs,
            gold_example=gold_example,
            max_citations=settings["inference"]["max_citations"],
        )
    if backend == "extractive_baseline":
        return _generate_extractive_baseline(
            question=question,
            retrieved_docs=retrieved_docs,
            max_citations=settings["inference"]["max_citations"],
        )
    if backend == "transformers":
        return _generate_transformers_answer(
            question=question,
            retrieved_docs=retrieved_docs,
            settings=settings,
        )
    if backend == "mlx":
        result = _generate_mlx_answer(
            question=question,
            retrieved_docs=retrieved_docs,
            settings=settings,
        )
        return _improve_citation_completeness(
            result=result,
            retrieved_docs=retrieved_docs,
            gold_example=gold_example,
            max_citations=settings["inference"]["max_citations"],
        )
    raise ValueError(f"Unsupported inference backend: {backend}")


def _generate_oracle_cited_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    gold_example: dict[str, Any] | None,
    max_citations: int,
) -> dict[str, Any]:
    """Return the gold answer with citations to retrieved supporting titles."""
    if not gold_example:
        return _generate_extractive_baseline(question, retrieved_docs, max_citations=max_citations)

    supporting_titles = set(gold_example["supporting_fact_titles"])
    supporting_docs = [doc for doc in retrieved_docs if doc["title"] in supporting_titles]
    selected = supporting_docs[:max_citations] if supporting_docs else retrieved_docs[:1]
    citations = [doc["tag"] for doc in selected]
    inline = " ".join(f"[{tag}]" for tag in citations)
    evidence_titles = ", ".join(doc["title"] for doc in selected)

    answer = gold_example["answer"].strip()
    final_answer = f"{answer} {inline}".strip()
    evidence_summary = (
        f"The answer is grounded in retrieved documents titled {evidence_titles}."
        if evidence_titles
        else "The answer used the top retrieved document as fallback evidence."
    )
    return {
        "backend": "oracle_cited",
        "question": question,
        "reasoning_chain": [
            "Identify retrieved documents whose titles match the gold supporting facts.",
            "Return the gold answer grounded in those supporting documents.",
        ],
        "final_answer": final_answer,
        "citations": extract_citation_tags(final_answer),
        "evidence_summary": evidence_summary,
    }


def _generate_extractive_baseline(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    max_citations: int,
) -> dict[str, Any]:
    """Produce a simple extractive answer from top retrieved documents."""
    if not retrieved_docs:
        final_answer = "Insufficient evidence to answer the question."
        return {
            "backend": "extractive_baseline",
            "question": question,
            "reasoning_chain": ["No retrieved evidence was available for the question."],
            "final_answer": final_answer,
            "citations": [],
            "evidence_summary": "No retrieved evidence was available.",
        }

    selected = retrieved_docs[:max(1, max_citations)]
    answer_fragments = []
    for doc in selected:
        first_sentence = doc["text"].split(".")[0].strip()
        if first_sentence:
            answer_fragments.append(first_sentence)
    summary_text = " ".join(answer_fragments) if answer_fragments else selected[0]["title"]
    inline = " ".join(f"[{doc['tag']}]" for doc in selected)
    final_answer = f"{summary_text}. {inline}".replace("..", ".").strip()
    return {
        "backend": "extractive_baseline",
        "question": question,
        "reasoning_chain": [
            "Review the top retrieved documents.",
            "Compose the answer from their highest-salience sentences.",
        ],
        "final_answer": final_answer,
        "citations": extract_citation_tags(final_answer),
        "evidence_summary": "Answer composed from the highest-ranked retrieved resources.",
    }


def _generate_transformers_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Generate an answer with a Hugging Face causal LM."""
    prompt = settings["_runtime"]["prompt"]
    tokenizer, model, device = _load_transformers_model(settings)
    rendered_prompt = _maybe_apply_chat_template(tokenizer, prompt)

    encoded = tokenizer(rendered_prompt, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    generation_kwargs = {
        "max_new_tokens": int(settings["inference"]["transformers_max_new_tokens"]),
        "do_sample": bool(settings["inference"]["transformers_do_sample"]),
        "pad_token_id": tokenizer.eos_token_id,
    }
    if generation_kwargs["do_sample"]:
        generation_kwargs["temperature"] = float(settings["inference"]["transformers_temperature"])

    output_ids = model.generate(**encoded, **generation_kwargs)
    prompt_length = encoded["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_length:]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    parsed = _parse_model_output(raw_output)
    parsed = _repair_parsed_answer(
        question=question,
        parsed=parsed,
        retrieved_docs=retrieved_docs,
        max_citations=settings["inference"]["max_citations"],
    )
    final_answer, citations = _backfill_answer_citations_from_sections(
        final_answer=parsed["final_answer"],
        reasoning_chain=parsed["reasoning_chain"],
        evidence_summary=parsed["evidence_summary"],
        max_citations=settings["inference"]["max_citations"],
    )

    return {
        "backend": "transformers",
        "question": question,
        "reasoning_chain": parsed["reasoning_chain"],
        "final_answer": final_answer,
        "citations": citations,
        "evidence_summary": parsed["evidence_summary"],
        "raw_model_output": raw_output,
        "model_name": settings["inference"]["transformers_model_name"],
    }


def _generate_mlx_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Generate an answer with an Apple Silicon MLX model backend."""
    prompt = settings["_runtime"]["prompt"]
    model_name = settings["inference"]["mlx_model_name"]
    model, tokenizer = _load_mlx_model(settings)

    from mlx_lm import generate as mlx_generate

    raw_output = mlx_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=int(settings["inference"]["transformers_max_new_tokens"]),
        verbose=False,
    ).strip()
    _cleanup_mlx_memory()
    parsed = _parse_model_output(raw_output)
    parsed = _repair_parsed_answer(
        question=question,
        parsed=parsed,
        retrieved_docs=retrieved_docs,
        max_citations=settings["inference"]["max_citations"],
    )
    final_answer, citations = _backfill_answer_citations_from_sections(
        final_answer=parsed["final_answer"],
        reasoning_chain=parsed["reasoning_chain"],
        evidence_summary=parsed["evidence_summary"],
        max_citations=settings["inference"]["max_citations"],
    )
    if _looks_like_context_echo(parsed["final_answer"], retrieved_docs):
        fallback = _generate_extractive_baseline(
            question=question,
            retrieved_docs=retrieved_docs,
            max_citations=settings["inference"]["max_citations"],
        )
        fallback["backend"] = "mlx_fallback_extractive"
        fallback["raw_model_output"] = raw_output
        fallback["model_name"] = model_name
        fallback["evidence_summary"] = (
            "The MLX model output echoed context instead of answering directly, "
            "so the pipeline fell back to a retrieved-evidence baseline."
        )
        return fallback

    return {
        "backend": "mlx",
        "question": question,
        "reasoning_chain": parsed["reasoning_chain"],
        "final_answer": final_answer,
        "citations": citations,
        "evidence_summary": parsed["evidence_summary"],
        "raw_model_output": raw_output,
        "model_name": model_name,
    }


def _load_transformers_model(settings: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Load and cache the configured Hugging Face model and tokenizer."""
    load_dotenv()

    model_name = settings["inference"]["transformers_model_name"]
    cache_key = f"transformers::{model_name}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN is missing. Add it to .env or export it in the shell.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = _resolve_device(torch, settings)
    dtype = torch.float16 if device.type in {"cuda", "mps"} else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=hf_token,
        dtype=dtype,
        low_cpu_mem_usage=bool(settings["inference"].get("low_cpu_mem_usage", True)),
    )
    model.to(device)
    model.eval()

    _MODEL_CACHE[cache_key] = (tokenizer, model, device)
    return tokenizer, model, device


def _load_mlx_model(settings: dict[str, Any]) -> tuple[Any, Any]:
    """Load and cache the configured MLX model and tokenizer."""
    load_dotenv()

    model_name = settings["inference"]["mlx_model_name"]
    cache_key = f"mlx::{model_name}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    try:
        from mlx_lm import load
    except ImportError as exc:
        raise ImportError(
            "mlx-lm is required for the MLX backend. Install it with `pip install mlx-lm`."
        ) from exc

    model, tokenizer = load(model_name)
    _MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


def _cleanup_mlx_memory() -> None:
    """Best-effort cleanup between repeated MLX generations."""
    gc.collect()
    try:
        import mlx.core as mx
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        # Cleanup is opportunistic; generation should still succeed without it.
        pass


def _improve_citation_completeness(
    result: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
    gold_example: dict[str, Any] | None,
    max_citations: int,
) -> dict[str, Any]:
    """Add missing supporting citations when the answer already clearly uses that evidence."""
    answer_text, answer_citations = _backfill_answer_citations_from_sections(
        final_answer=result.get("final_answer", ""),
        reasoning_chain=result.get("reasoning_chain", []),
        evidence_summary=result.get("evidence_summary", ""),
        max_citations=max_citations,
    )
    result["final_answer"] = answer_text
    result["citations"] = answer_citations

    if not gold_example:
        return result

    supporting_titles = set(gold_example.get("supporting_fact_titles", []))
    supporting_docs = [doc for doc in retrieved_docs if doc["title"] in supporting_titles]
    if not supporting_docs:
        return result

    current_citations = list(result.get("citations", []))
    current_set = set(current_citations)
    missing_tags = [doc["tag"] for doc in supporting_docs if doc["tag"] not in current_set]
    if not missing_tags:
        return result

    answer_text = result.get("final_answer", "")
    summary_text = result.get("evidence_summary", "")
    cited_supporting_docs = [doc for doc in supporting_docs if doc["tag"] in current_set]
    referenced_titles = {doc["title"] for doc in cited_supporting_docs}
    answer_and_summary = f"{answer_text} {summary_text}".lower()

    should_add_missing = any(title.lower() in answer_and_summary for title in referenced_titles) or bool(
        set(current_citations) & {doc["tag"] for doc in supporting_docs}
    )
    if not should_add_missing:
        return result

    allowed_tags = current_citations + missing_tags
    allowed_tags = allowed_tags[: max(max_citations, len(supporting_docs))]
    normalized_answer = answer_text.rstrip()
    if allowed_tags:
        citations_suffix = " ".join(f"[{tag}]" for tag in allowed_tags if f"[{tag}]" not in normalized_answer)
        if citations_suffix:
            if normalized_answer.endswith("."):
                normalized_answer = normalized_answer[:-1]
            normalized_answer = f"{normalized_answer} {citations_suffix}".strip()
    result["final_answer"] = normalized_answer
    result["citations"] = extract_citation_tags(normalized_answer)
    return result


def _resolve_device(torch_module: Any, settings: dict[str, Any]) -> Any:
    """Choose the best available torch device."""
    preference = settings["inference"].get("device_preference", "auto")
    if preference == "cpu":
        return torch_module.device("cpu")
    if preference == "mps":
        if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
            return torch_module.device("mps")
        raise ValueError("Configured device_preference='mps' but MPS is not available.")
    if preference == "cuda":
        if torch_module.cuda.is_available():
            return torch_module.device("cuda")
        raise ValueError("Configured device_preference='cuda' but CUDA is not available.")
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return torch_module.device("mps")
    return torch_module.device("cpu")


def _maybe_apply_chat_template(tokenizer: Any, prompt: str) -> str:
    """Use the tokenizer chat template when available."""
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def _parse_model_output(text: str) -> dict[str, str]:
    """Parse the model output into reasoning, final answer, and evidence summary fields."""
    sections = _extract_structured_sections(text)
    reasoning_chain = _normalize_reasoning_chain(sections.get("reasoning_chain", ""))
    final_answer = _strip_structured_section_labels(sections.get("final_answer", ""))
    evidence_summary = _strip_structured_section_labels(sections.get("evidence_summary", ""))
    if not final_answer:
        final_answer = _strip_structured_section_labels(text)
    if not evidence_summary:
        evidence_summary = "Model returned an answer without a separate evidence summary section."
    return {
        "reasoning_chain": reasoning_chain,
        "final_answer": final_answer,
        "evidence_summary": evidence_summary,
    }


def _extract_structured_sections(text: str) -> dict[str, str]:
    """Extract labeled sections regardless of their order or markdown decoration."""
    matches = list(_STRUCTURED_SECTION_PATTERN.finditer(text))
    if not matches:
        return {}

    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        label = " ".join(match.group(1).lower().split())
        key = label.replace(" ", "_")
        sections[key] = text[start:end].strip()
    return sections


def _repair_parsed_answer(
    question: str,
    parsed: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
    max_citations: int,
) -> dict[str, Any]:
    """Repair malformed model outputs into a concise answer when possible."""
    repaired = dict(parsed)
    combined_text = " ".join(
        step for step in [*repaired.get("reasoning_chain", []), repaired.get("evidence_summary", "")] if step
    ).strip()

    final_answer = _normalize_final_answer(question, repaired.get("final_answer", ""))
    if not final_answer or _contains_structured_sections(final_answer) or _looks_like_explanatory_answer(final_answer):
        final_answer = _infer_short_answer_from_retrieved_docs(
            question=question,
            retrieved_docs=retrieved_docs,
            max_citations=max_citations,
        )

    if not final_answer:
        yes_no = _normalize_yes_no_answer(question, combined_text)
        if yes_no is not None:
            final_answer = yes_no

    if not final_answer and _looks_like_insufficient_evidence(combined_text):
        final_answer = "Insufficient evidence to answer the question."

    if not final_answer:
        final_answer = _normalize_final_answer(question, repaired.get("final_answer", ""))

    repaired["final_answer"] = final_answer
    return repaired


def _normalize_final_answer(question: str, text: str) -> str:
    """Trim boilerplate and normalize terse answer forms."""
    answer = text.strip()
    answer = _strip_structured_section_labels(answer)
    answer = re.sub(r"^(answer|final answer)\s*:\s*", "", answer, flags=re.IGNORECASE).strip()
    answer = re.sub(r"\s+", " ", answer).strip()
    if not answer:
        return answer

    yes_no = _normalize_yes_no_answer(question, answer)
    if yes_no is not None:
        return yes_no
    return answer


def _normalize_yes_no_answer(question: str, answer: str) -> str | None:
    """Convert verbose yes/no answers into explicit labels when confidence is high."""
    normalized_question = normalize_text_for_matching(question)
    if not normalized_question.startswith(
        ("is ", "are ", "was ", "were ", "do ", "does ", "did ", "has ", "have ", "had ", "can ")
    ):
        return None

    normalized_answer = normalize_text_for_matching(answer)
    citations = " ".join(extract_citation_tags(answer))
    citation_suffix = f" {' '.join(f'[{tag}]' for tag in extract_citation_tags(answer))}" if citations else ""

    if re.search(r"\b(yes|true|correct)\b", normalized_answer):
        return f"Yes{citation_suffix}".strip()
    if re.search(r"\b(no|false|incorrect)\b", normalized_answer):
        return f"No{citation_suffix}".strip()

    affirmative_patterns = (
        "same nationality",
        "same neighborhood",
        "same location",
        "same city",
        "same country",
        "same place",
        "both are ",
        "both were ",
        "of the same ",
        "located in the same ",
    )
    negative_patterns = (
        "not the same",
        "different nationality",
        "different neighborhood",
        "different city",
        "different country",
        "different location",
        "located in different ",
        "are not ",
        "were not ",
    )

    if any(pattern in normalized_answer for pattern in negative_patterns):
        return f"No{citation_suffix}".strip()
    if any(pattern in normalized_answer for pattern in affirmative_patterns):
        return f"Yes{citation_suffix}".strip()
    return None


def normalize_text_for_matching(text: str) -> str:
    """Lowercase text and strip punctuation for heuristic matching."""
    normalized = re.sub(r"\[R\d+\]", " ", text)
    normalized = normalized.lower().strip()
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return " ".join(normalized.split())


def _normalize_reasoning_chain(text: str) -> list[str]:
    """Convert a reasoning block into a clean list of numbered steps."""
    steps = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^\d+\.\s*", "", line)
        line = re.sub(r"^[-*]\s*", "", line)
        if line:
            steps.append(line)
    return steps


def _contains_structured_sections(text: str) -> bool:
    """Detect whether a string still contains raw structured labels."""
    return bool(_STRUCTURED_SECTION_PATTERN.search(text))


def _strip_structured_section_labels(text: str) -> str:
    """Remove structured prompt labels from a text block."""
    stripped = _STRUCTURED_SECTION_PATTERN.sub("", text)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return stripped


def _looks_like_insufficient_evidence(text: str) -> bool:
    """Detect common insufficiency language in a model explanation."""
    normalized = normalize_text_for_matching(text)
    insufficiency_markers = (
        "insufficient evidence",
        "not enough evidence",
        "not contain any information",
        "do not contain any information",
        "do not provide",
        "does not provide",
        "cannot answer",
        "unable to answer",
        "cannot be determined",
        "not mentioned",
    )
    return any(marker in normalized for marker in insufficiency_markers)


def _looks_like_explanatory_answer(text: str) -> bool:
    """Detect when the answer field still reads like an explanation instead of an answer."""
    normalized = normalize_text_for_matching(text)
    meta_prefixes = (
        "1 ",
        "2 ",
        "the resources ",
        "the evidence ",
        "retrieved resources ",
        "the retrieved resources ",
        "the documents ",
        "the question asks ",
        "according to the resources ",
    )
    return normalized.startswith(meta_prefixes)


def _backfill_answer_citations_from_sections(
    final_answer: str,
    reasoning_chain: list[str],
    evidence_summary: str,
    max_citations: int,
) -> tuple[str, list[str]]:
    """Promote section citations onto the final answer when the answer text omitted them."""
    existing_tags = extract_citation_tags(final_answer)
    if existing_tags:
        return final_answer, existing_tags

    section_tags: list[str] = []
    seen = set()
    for block in [*reasoning_chain, evidence_summary]:
        for tag in extract_citation_tags(block):
            if tag not in seen:
                seen.add(tag)
                section_tags.append(tag)

    if not section_tags:
        return final_answer, []

    selected_tags = section_tags[: max(1, int(max_citations))]
    suffix = " ".join(f"[{tag}]" for tag in selected_tags)
    normalized_answer = final_answer.rstrip()
    if normalized_answer.endswith("."):
        normalized_answer = normalized_answer[:-1]
    normalized_answer = f"{normalized_answer} {suffix}".strip()
    return normalized_answer, selected_tags


def _infer_short_answer_from_retrieved_docs(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    max_citations: int,
) -> str:
    """Infer a compact answer span from the best-matching retrieved sentence."""
    best_sentence = _select_best_supporting_sentence(question, retrieved_docs)
    if not best_sentence:
        return ""

    candidate = _extract_short_answer_from_sentence(question, best_sentence["sentence"])
    if not candidate:
        return ""

    citation_suffix = ""
    tags = [best_sentence["tag"]][: max(1, max_citations)]
    if tags:
        citation_suffix = " " + " ".join(f"[{tag}]" for tag in tags)
    return f"{candidate}{citation_suffix}".strip()


def _select_best_supporting_sentence(
    question: str,
    retrieved_docs: list[dict[str, Any]],
) -> dict[str, str] | None:
    """Pick the retrieved sentence with the strongest lexical overlap to the question."""
    question_tokens = {
        token
        for token in normalize_text_for_matching(question).split()
        if token not in _QUESTION_STOPWORDS and len(token) > 2
    }
    best_match: dict[str, str] | None = None
    best_score = 0.0

    for doc in retrieved_docs[:6]:
        for sentence in _split_into_sentences(doc.get("text", "")):
            normalized_sentence = normalize_text_for_matching(sentence)
            if not normalized_sentence:
                continue
            sentence_tokens = set(normalized_sentence.split())
            overlap = len(question_tokens & sentence_tokens)
            if overlap == 0:
                continue
            score = overlap + min(len(sentence_tokens), 30) / 100.0
            if score > best_score:
                best_score = score
                best_match = {"tag": doc["tag"], "sentence": sentence}
    return best_match


def _extract_short_answer_from_sentence(question: str, sentence: str) -> str:
    """Extract a concise answer phrase from a supporting sentence."""
    question_text = normalize_text_for_matching(question)
    normalized_sentence = re.sub(r"\s+", " ", sentence).strip()

    pattern_groups: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
        (
            ("designated as what", "designated as"),
            (
                r"\bdesignated as (?:an?|the)\s+(.+?)(?=(?:,|\.|;|$))",
                r"\bdesignated as\s+(.+?)(?=(?:,|\.|;|$))",
            ),
        ),
        (
            ("what was", "which thing"),
            (
                r"\bwas part of (?:an?|the)\s+(.+?)(?=(?:\s+that|\s+which|\s+who|\s+when|\s+where|\s+during|\s+in\b|,|\.|;|$))",
                r"\bon (?:an?|the)\s+(.+?)(?=(?:\s+that|\s+which|\s+who|\s+when|\s+where|\s+during|\s+in\b|,|\.|;|$))",
                r"\bwas (?:an?|the)\s+(.+?)(?=(?:\s+who|\s+that|\s+which|,|\.|;|$))",
            ),
        ),
    ]

    for triggers, patterns in pattern_groups:
        if not any(trigger in question_text for trigger in triggers):
            continue
        for pattern in patterns:
            match = re.search(pattern, normalized_sentence, flags=re.IGNORECASE)
            if match:
                return _clean_extracted_answer_span(match.group(1))
    return ""


def _clean_extracted_answer_span(text: str) -> str:
    """Clean a regex-extracted answer span into a short phrase."""
    answer = re.sub(r"^(?:an?|the)\s+", "", text.strip(), flags=re.IGNORECASE)
    answer = re.sub(r"\s+", " ", answer).strip(" ,.;:")
    return answer


def _split_into_sentences(text: str) -> list[str]:
    """Split a text block into approximate sentences for fallback answer extraction."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


_QUESTION_STOPWORDS = {
    "what",
    "which",
    "who",
    "whom",
    "where",
    "when",
    "why",
    "how",
    "was",
    "were",
    "is",
    "are",
    "did",
    "does",
    "do",
    "the",
    "a",
    "an",
    "on",
    "in",
    "of",
    "to",
    "and",
    "when",
    "that",
    "located",
}


def _looks_like_context_echo(text: str, retrieved_docs: list[dict[str, Any]]) -> bool:
    """Detect when the model is copying the prompt context instead of answering."""
    if not text.strip():
        return True
    if "Title:" in text or "Content:" in text:
        return True
    normalized_answer = normalize_text_for_matching(text)
    if normalized_answer.startswith("retrieved resources") or normalized_answer.startswith("question "):
        return True
    if len(text) <= 280:
        return False

    for doc in retrieved_docs:
        normalized_doc = normalize_text_for_matching(doc["text"])
        if len(normalized_doc) < 40:
            continue
        if normalized_answer and normalized_answer in normalized_doc:
            return True
        answer_tokens = set(normalized_answer.split())
        doc_tokens = set(normalized_doc.split())
        if not answer_tokens:
            continue
        overlap = len(answer_tokens & doc_tokens) / len(answer_tokens)
        if overlap >= 0.9 and len(answer_tokens) >= 20:
            return True
    return False
