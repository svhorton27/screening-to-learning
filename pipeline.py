"""BRIGANCE reading, ELOF retrieval, saved-model inference, and output checks."""
import hashlib
import base64
import json
import os
import re
import threading
from pathlib import Path

import pymupdf
from jsonschema import Draft202012Validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ITEMS = {
    "6A.1": {"label": "Understands two", "quantity": 2},
    "6A.2": {"label": "Understands three", "quantity": 3},
    "6A.3": {"label": "Understands five", "quantity": 5},
}
STATUSES = {"demonstrated", "not_demonstrated", "not_administered", "missing", "unclear"}
PROMPTS = json.loads((BASE_DIR / "data/prompts.json").read_text())
FIELDS = ["decision", "selected_item", "learning_focus", "screening_evidence",
          "activity", "observation_prompt", "elof_goal_id", "source_page"]
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": FIELDS,
    "properties": {key: {"type": ["string", "null"]} for key in FIELDS},
}
SCHEMA["properties"]["decision"] = {"enum": ["suggestion", "clarify_record", "no_priority_identified"]}
SCHEMA["properties"]["selected_item"] = {"enum": list(ITEMS) + [None]}
SCHEMA["properties"]["screening_evidence"] = {"type": "string", "minLength": 1}
SCHEMA["properties"]["source_page"] = {"type": ["integer", "null"]}
VALIDATOR = Draft202012Validator(SCHEMA)
ITEM_RESULT_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'required': ['status', 'evidence'], 'properties': {
        'status': {'type': 'string', 'enum': sorted(STATUSES)}, 'evidence': {'type': 'string'}}}
EXTRACTION_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'required': ['form_type', 'age_months', 'items', 'review_notes'], 'properties': {
        'form_type': {'type': 'string', 'enum': ['three_year_old', 'other', 'unclear']},
        'age_months': {'type': ['integer', 'null']},
        'items': {'type': 'object', 'additionalProperties': False, 'required': list(ITEMS),
                  'properties': {key: ITEM_RESULT_SCHEMA for key in ITEMS}},
        'review_notes': {'type': 'array', 'items': {'type': 'string'}}}}


class PDFExtractionError(ValueError):
    """An extraction-stage error that does not expose source records or credentials."""


def parse_extraction(response):
    if response.status != 'completed':
        raise PDFExtractionError('The PDF reader did not finish its response.')
    for item in getattr(response, 'output', []) or []:
        for part in getattr(item, 'content', []) or []:
            if getattr(part, 'type', None) == 'refusal':
                raise PDFExtractionError('The PDF reader could not process this document.')
    raw = getattr(response, 'output_text', '') or ''
    if not raw.strip():
        raise PDFExtractionError('The PDF reader returned no readable item results.')
    # Accept a complete JSON fence from older responses, never arbitrary surrounding prose.
    fenced = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', raw, flags=re.S | re.I)
    if fenced:
        raw = fenced.group(1)
    try:
        record = read_json(raw)
    except (ValueError, TypeError):
        raise PDFExtractionError('The PDF reader returned an unreadable structured response.') from None
    if list(Draft202012Validator(EXTRACTION_SCHEMA).iter_errors(record)):
        raise PDFExtractionError('The PDF reader did not return the required item-result fields.')
    return record


def read_json(text):
    """Reject duplicate keys and nonfinite numbers rather than silently accepting them."""
    def pairs(entries):
        output = {}
        for key, value in entries:
            if key in output:
                raise ValueError(f"Duplicate JSON field: {key}")
            output[key] = value
        return output

    def reject(value):
        raise ValueError(f"Invalid JSON number: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=reject)


def pdf_preview(pdf_bytes):
    if len(pdf_bytes) > 15 * 1024 * 1024:
        raise ValueError("Use a single-page PDF smaller than 15 MB.")
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass or len(document) != 1:
                raise ValueError("Use one unlocked, completed three-year-old data sheet.")
            return document[0].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).tobytes("png")
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ValueError("The file could not be opened as a PDF.") from error


def extraction_issues(record):
    issues = []
    if not isinstance(record, dict):
        return ["The PDF reader did not return an object."]
    if record.get("form_type") != "three_year_old":
        issues.append("This version supports the three-year-old BRIGANCE form only.")
    age = record.get("age_months")
    if type(age) is not int or not 36 <= age < 48:
        issues.append("The recorded age must be readable and between 36 and 47 months.")
    entries = record.get("items")
    if not isinstance(entries, dict) or set(entries) != set(ITEMS):
        return issues + ["The reader must return all three number-concept items."]
    for item, result in entries.items():
        if not isinstance(result, dict) or result.get("status") not in STATUSES:
            issues.append(f"{item} has an unsupported status.")
        elif not isinstance(result.get("evidence"), str) or not result["evidence"].strip():
            issues.append(f"{item} needs a description of its visible marking.")
        elif result["status"] in {"missing", "unclear"}:
            issues.append(f"{item} is {result['status']}. Provide a clearer or completed sheet.")
    if not isinstance(record.get("review_notes"), list) or not all(
            isinstance(value, str) for value in record.get("review_notes", [])):
        issues.append("The reader returned invalid review notes.")
    return issues


def focused_item_images(pdf_bytes):
    """Render unchanged pixels from the uploaded three-year-old form, not a saved example.

    Text coordinates locate the row; only the vision reader interprets pen marks.
    If a scanned page has no usable text positions, supply a high-resolution page.
    No status is inferred from a score, watermark, or source filename.
    """
    with pymupdf.open(stream=pdf_bytes, filetype='pdf') as document:
        page = document[0]
        words = page.get_text('words')
        text = ' '.join(page.get_text().split()).lower()
        three_year_old = bool(re.search(r'three[\s–—-]*year[\s–—-]*old', text))
        for header in page.search_for('6A') if three_year_old else []:
            next_headers = [r for r in page.search_for('7A') if r.y0 > header.y1]
            if not next_headers:
                continue
            bottom = min(r.y0 for r in next_headers) - .5
            if not 10 < bottom - header.y0 < page.rect.height * .2:
                continue
            main = pymupdf.Rect(max(0, header.x0 - 8), max(0, header.y0 - 3),
                                min(page.rect.width, page.rect.width * .68), bottom)
            row_text = page.get_text(clip=main).lower()
            if not all(term in row_text for term in ['understands', 'number', 'concepts', 'two', 'three', 'five']):
                continue
            scale = min(6, 1900 / main.width)
            images = [('Section 6A close-up', page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=main).tobytes('png'))]
            for number, label in enumerate(['two', 'three', 'five'], 1):
                candidates = [w for w in words if w[4].lower() == label and header.y1 <= w[1] < bottom]
                if len(candidates) != 1:
                    continue
                word = candidates[0]
                prefixes = [w for w in words if w[4].rstrip('.)') == str(number)
                            and abs(w[1] - word[1]) < 4 and 0 < word[0] - w[2] < 12]
                if len(prefixes) != 1:
                    continue
                prefix = prefixes[0]
                clip = pymupdf.Rect(max(0, prefix[0] - 8), max(main.y0, word[1] - 8),
                                    min(main.x1, word[2] + 8), min(bottom, word[3] + 8))
                image = page.get_pixmap(matrix=pymupdf.Matrix(8, 8), clip=clip).tobytes('png')
                images.append((f'6A.{number}: understands {label}; inspect its item-number marking', image))
            return images
        scale = min(3, 2000 / max(page.rect.width, page.rect.height))
        return [('High-resolution uploaded page; inspect section 6A',
                 page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes('png'))]


def extract_pdf(pdf_bytes, api_key):
    # The upload is deleted from the API after inference. No PDF is written locally.
    from openai import OpenAI
    pdf_preview(pdf_bytes)
    client = OpenAI(api_key=api_key, timeout=120, max_retries=0)
    upload = client.files.create(file=("screening.pdf", pdf_bytes, "application/pdf"), purpose="user_data")
    try:
        content = [{'type': 'input_file', 'file_id': upload.id, 'detail': 'high'}]
        for label, png in focused_item_images(pdf_bytes):
            content.extend([
                {'type': 'input_text', 'text': label},
                {'type': 'input_image', 'detail': 'high',
                 'image_url': 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')}])
        content.append({'type': 'input_text', 'text': PROMPTS['item_prompt'] +
            '\nThe additional images are enlarged, unchanged views of this same uploaded sheet. '
            'Read the age from the full document and inspect each numbered mark in the close-ups. '
            'A localized slash through an item number means not_demonstrated; a circle means demonstrated. '
            'The broad diagonal example watermark is not an item result. A label partly covered by that '
            'watermark does not make its item number unmarked. Use missing only for an actually blank '
            'item-number marking, and unclear when the marking cannot be distinguished. Do not infer '
            'which item failed from the section score or from another child’s example.'})
        response = client.responses.create(
            model="gpt-4.1-mini-2025-04-14", temperature=0,
            max_output_tokens=2500, store=False,
            text={'format': {'type': 'json_schema', 'name': 'brigance_item_results',
                             'strict': True, 'schema': EXTRACTION_SCHEMA}},
            input=[{'role': 'user', 'content': content}],
        )
        return parse_extraction(response)
    finally:
        try:
            client.files.delete(upload.id)
        except Exception:
            # A cleanup failure must not hide the actual extraction error.
            pass


def build_corpus(pdf_path):
    # These coordinates reproduce the supplied ELOF PDF's 36–48-month column.
    corpus = []
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, 1):
            blocks = page.get_text("blocks")
            goals = sorted([b for b in blocks if re.search(r"Goal P-MATH \d+\.", b[4])], key=lambda b: b[1])
            for i, block in enumerate(goals):
                match = re.search(r"Goal (P-MATH \d+)\.\s+(.+)", block[4], re.S)
                end_y = goals[i + 1][1] - 4 if i + 1 < len(goals) else 730
                headers = [b for b in blocks if block[3] < b[1] < end_y and "36 to 48 Months" in b[4]]
                if not headers:
                    raise ValueError("ELOF table layout changed; inspect the progression extraction.")
                header = min(headers, key=lambda b: b[1])
                progression = " ".join(page.get_text("text", clip=pymupdf.Rect(68, header[3] + 5, 224, end_y)).split())
                if not progression:
                    raise ValueError("An ELOF progression could not be read.")
                goal_id = match.group(1)
                corpus.append({"chunk_id": f"{goal_id.replace(' ', '_')}_36_48",
                               "goal_id": goal_id, "age_band": "36–48 months", "source_page": page_number,
                               "goal_statement": " ".join(match.group(2).split()), "progression": progression})
    if len(corpus) != 10 or len({row["goal_id"] for row in corpus}) != 10:
        raise ValueError("Expected ten ELOF preschool mathematics goals.")
    return corpus


def expected_selection(extraction):
    statuses = {item: extraction["items"][item]["status"] for item in ITEMS}
    selected = next((item for item in ITEMS if statuses[item] == "not_demonstrated"), None)
    if selected:
        return "suggestion", selected
    decision = "no_priority_identified" if all(s == "demonstrated" for s in statuses.values()) else "clarify_record"
    return decision, None


def retrieve(extraction, corpus):
    _, selected = expected_selection(extraction)
    if selected is None:
        return []
    query = (f"{ITEMS[selected]['label']} understanding numbers and quantities how many objects "
             "counting small groups one-to-one correspondence cardinality")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform([r["goal_statement"] + " " + r["progression"] for r in corpus])
    scores = cosine_similarity(vectorizer.transform([query]), vectors).ravel()
    return [{**corpus[int(i)], "retrieval_score": float(scores[int(i)])}
            for i in scores.argsort()[::-1][:2] if scores[int(i)] > 0]


def messages(extraction, passages, system_prompt):
    # Keep the Milestone 3 input representation. Do not inject the expected answer.
    statuses = {item: extraction["items"][item]["status"] for item in ITEMS}
    text = (f"Age in months: {extraction['age_months']}\nAssessment: Three-year-old BRIGANCE 6A, Understands Number Concepts\n" +
            "\n".join(f"{item} ({ITEMS[item]['label']}): {status}" for item, status in statuses.items()) +
            "\nRetrieved ELOF context (ranked): " + json.dumps(passages, ensure_ascii=False) +
            "\nDraft a learning suggestion or explain why a focus cannot be selected.")
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]


def model_metadata(model_dir):
    directory = Path(model_dir).expanduser().resolve()
    required = [directory / "config.json", directory / "tokenizer_config.json",
                directory.parent / "training_completed.json", directory.parent / "configuration.json"]
    missing = [p.name for p in required if not p.is_file()]
    if not list(directory.glob("*.safetensors")):
        missing.append("model.safetensors")
    if missing:
        raise ValueError("Connect the saved Milestone 3 run. Missing: " + ", ".join(missing))
    try:
        completed = read_json(required[2].read_text())
        configuration = read_json(required[3].read_text())
    except (ValueError, TypeError, UnicodeError):
        raise ValueError('The saved run metadata is unreadable. Restore configuration.json and training_completed.json from the completed Milestone 3 run.') from None
    if not isinstance(completed, dict) or not isinstance(configuration, dict):
        raise ValueError('The saved run metadata must contain the original JSON objects from Milestone 3.')
    if (completed.get("status") != "completed" or completed.get("base_model") != BASE_MODEL or
            completed.get("trainable_parameters") != 134515008 or
            completed.get("total_parameters") != 134515008 or configuration.get("base_model") != BASE_MODEL):
        raise ValueError("This folder does not match the completed full recommendation fine-tuning run.")
    if configuration.get("system_prompt") != PROMPTS["SYSTEM_PROMPT"]:
        raise ValueError("The saved model's prompt does not match this recommendation task.")
    return {"directory": str(directory), "run_id": directory.parent.name,
            "finished_at": completed.get("finished_at"), "parameters": completed["total_parameters"],
            "system_prompt": configuration["system_prompt"]}


class RecommendationModel:
    def __init__(self, model_dir):
        self.metadata = model_metadata(model_dir)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        directory = self.metadata["directory"]
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float32, attn_implementation="eager").to(self.device)
        self.model.eval()
        self.model.config.use_cache = True
        self.lock = threading.Lock()

    def generate(self, extraction, passages):
        request = messages(extraction, passages, self.metadata["system_prompt"])
        return self._generate_messages(request)

    def revise(self, extraction, passages, previous_raw, failed_checks):
        """One fresh generation from these same weights, with explicit validation feedback."""
        request = correction_messages(extraction, passages, self.metadata['system_prompt'],
                                      previous_raw, failed_checks)
        return self._generate_messages(request)

    def _generate_messages(self, request):
        torch = self.torch
        ids = self.tokenizer.apply_chat_template(request, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(self.device)
        if ids.shape[1] + 700 > self.model.config.max_position_embeddings:
            raise ValueError("The input exceeds the trained model's context allowance.")
        with self.lock, torch.inference_mode():
            output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                         max_new_tokens=700, do_sample=False,
                                         pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        tokens = output[0, ids.shape[1]:]
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip(), int(tokens[-1]) in eos


def validate_recommendation(raw, extraction, passages, completed=True):
    """Apply bounded checks, never rewrite a failing answer into a passing one."""
    checks = []
    def check(label, passed, detail):
        checks.append({"check": label, "passed": bool(passed), "detail": detail})
    check("Generation completed", completed, "The response ended before the token limit." if completed else "The response reached the token limit.")
    try:
        result = read_json(raw)
        errors = sorted(VALIDATOR.iter_errors(result), key=lambda e: str(e.path))
        if errors:
            raise ValueError(errors[0].message)
    except (ValueError, TypeError) as error:
        check("Required response fields", False, str(error))
        return None, checks
    check("Required response fields", True, "JSON contains the required fields and supported types.")
    decision, expected = expected_selection(extraction)
    check("Decision follows the record", result["decision"] == decision,
          f"Expected {decision}; model returned {result['decision']}.")
    chosen = result["selected_item"]
    check("Focus follows the item evidence", chosen == expected,
          f"Expected {expected or 'no selected item'}; model returned {chosen or 'no selected item'}.")
    if decision != "suggestion":
        null_keys = [key for key in FIELDS if key not in ["decision", "screening_evidence"]]
        check("No unsupported activity", all(result[key] is None for key in null_keys),
              "Recommendation and reference fields must remain blank for a no-suggestion decision.")
        return result, checks
    check("Selected item was not demonstrated", chosen in ITEMS and extraction["items"][chosen]["status"] == "not_demonstrated",
          "A demonstrated, missing, unclear, or unadministered item cannot be called not demonstrated.")
    quantity = ITEMS[expected]["quantity"]
    word = {2: "two", 3: "three", 5: "five"}[quantity]
    for key, label in [("learning_focus", "Focus quantity"), ("activity", "Activity quantity"), ("observation_prompt", "Observation quantity")]:
        value = result[key] or ""
        found = set(re.findall(r"\b(?:two|three|five|\d+)\b", value.lower()))
        matches = bool(found & {str(quantity), word}) and not (found - {str(quantity), word})
        check(label, matches, f"The text must explicitly use {quantity} ({word}) and no conflicting quantity.")
    evidence = result["screening_evidence"].lower()
    check("Explanation names the expected evidence", expected.lower() in evidence and
          bool(re.search(r"not[ _-]demonstrated", evidence)),
          f"The explanation must identify {expected} as not demonstrated.")
    source_ok = bool(passages) and result["elof_goal_id"] == passages[0]["goal_id"] and result["source_page"] == passages[0]["source_page"]
    check("Reference matches retrieved context", source_ok, "The goal and PDF page must match the first-ranked retrieved passage.")
    unsupported = re.search(r"\b(?:diagnos\w*|developmental delay|within normal limits|on track|guaranteed|age.appropriate development)\b",
                            " ".join(str(result[k] or "") for k in FIELDS), re.I)
    check("No listed diagnostic or guaranteed claim", unsupported is None,
          "This wording check covers a limited set of unsupported claims, not all possible statements.")
    return result, checks


def correction_messages(extraction, passages, system_prompt, previous_raw, checks):
    feedback = [{'check': row['check'], 'detail': row['detail']} for row in checks if not row['passed']]
    request = messages(extraction, passages, system_prompt)
    request.extend([
        {'role': 'assistant', 'content': previous_raw},
        {'role': 'user', 'content':
            'Your previous response was withheld because it failed validation. '
            'Re-read the original screening results and retrieved context above. '
            'Return one complete corrected JSON response using exactly the original required fields. '
            'Correct the selected item, focus, evidence, activity, observation, and citation together; '
            'changing only the selected_item field is not sufficient. '
            'Do not change the input evidence or claim an unrecorded result. '
            'If no supported suggestion can be made, follow the original decision rules. '
            'Failed checks: ' + json.dumps(feedback, ensure_ascii=False)}])
    return request


def recommend_with_one_correction(model, extraction, passages, initial_raw=None, initial_completed=True):
    """At most two model generations. Never call the PDF reader or rewrite model text.

    initial_raw allows an existing failed result to be revised without repeating extraction
    or the original generation. Both raw outputs and their independent checks are retained.
    """
    attempts = []

    def assess(raw, completed, kind):
        answer, checks = validate_recommendation(raw, extraction, passages, completed)
        attempt = {'kind': kind, 'raw': raw, 'completed': completed,
                   'answer': answer, 'checks': checks,
                   'accepted': bool(checks) and all(row['passed'] for row in checks)}
        attempts.append(attempt)
        return attempt

    if initial_raw is None:
        initial_raw, initial_completed = model.generate(extraction, passages)
    initial = assess(initial_raw, initial_completed, 'initial')
    error_type = None
    attempted = not initial['accepted']
    if attempted:
        try:
            raw, completed = model.revise(extraction, passages, initial_raw, initial['checks'])
            assess(raw, completed, 'correction')
        except Exception as error:
            # Preserve the original failed attempt if revision cannot finish.
            error_type = type(error).__name__
    return {'attempts': attempts, 'correction_attempted': attempted,
            'correction_error_type': error_type}


def document_hash(pdf_bytes):
    return hashlib.sha256(pdf_bytes).hexdigest()
