# Screening to Learning

**Bridging the gap between developmental screening and instruction with Generative AI.**

I developed this graduate research prototype to explore how educators could turn recorded screening results into actionable learning opportunities. Screening provides information about demonstrated skills, but educators still need to interpret the results, locate relevant developmental guidance, and plan activities. My application supports that transition while retaining educator judgment.

![Application architecture](docs/cover.svg)

## How it works

1. A Streamlit interface accepts a completed three-year-old screening PDF.
2. OpenAI GPT-4.1 mini extracts age and item-level markings using a strict JSON schema and focused image crops.
3. TF-IDF and cosine similarity retrieve relevant preschool mathematics guidance from the Head Start Early Learning Outcomes Framework (ELOF).
4. A locally loaded, fully fine-tuned SmolLM2-135M-Instruct model drafts a learning activity, observation prompt and supporting reference.
5. Deterministic checks compare the response with the extracted evidence and retrieved reference. One correction attempt is allowed; failed outputs are withheld.

The prototype is limited to ages 36–47 months and three number-concept skills. It does not diagnose development.

## Model development and evaluation

My starting model returned the correct response format but sometimes recommended the wrong skill. I continued full-parameter fine-tuning (134,515,008 trainable parameters), balancing 300 constructed examples across five categories, varying activity wording, and weighting decision, selected-item and quantity tokens more heavily. Checkpoints were selected using generated validation responses rather than token accuracy alone.

| Recorded benchmark | Starting checkpoint | Revised checkpoint |
|---|---:|---:|
| Valid response structure | 25/25 | 25/25 |
| All implemented checks | 18/25 (72%) | 24/25 (96%) |
| Activity cases | 5/12 (41.7%) | 12/12 (100%) |
| Additional skill/age checks | Not measured | 9/9 |

![Recorded evaluation](docs/evaluation.png)

The test cases were constructed, and the benchmark was reused during development. The training changes were made together, so the improvement cannot be attributed to any one change. One clarification case still failed, and the held-out set contained no all-demonstrated cases. The nine additional checks are separate from held-out evaluation. These results do not establish real-world extraction accuracy or educational effectiveness.

## Recorded application example

![Cropped recorded application recommendation](docs/recommendation.png)

The example records two and three as demonstrated, and five as not demonstrated. The revised model generated a groups-of-five activity. The separate [starting-model failure](examples/starting-model-failure.json) records an earlier incorrect response, not the revised result or new inference.

## Repository contents

- `app.py` — Streamlit interface
- `pipeline.py` — PDF extraction, retrieval, local model inference and checks
- `settings.py` — environment-based configuration
- `data/prompts.json` — extraction and recommendation prompts
- `examples/` — archived, non-identifying item-level example
- `docs/` — architecture, benchmark and recorded application visuals

## Local setup (requires original project assets)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and supply your own API key and path to the completed revised model checkpoint. The checkpoint must include model/tokenizer files and the original run metadata (`configuration.json` and `training_completed.json` in its parent folder). The original ELOF PDF used for this project must be placed at `data/elof_framework.pdf`; the retrieval code uses the layout and page positions of that specific version. Obtain the framework from its official publisher, the Office of Head Start, and verify compatibility before use.

```bash
streamlit run app.py
```

This public repository is a source-code and recorded-results showcase, not a self-contained runnable distribution. Model weights, full training notebooks, training helper modules, datasets and original framework PDF are not included. Live inference requires those applicable external assets and a paid API credential. No live deployment is claimed. The public package has not been end-to-end rerun.

## Responsible AI

Use synthetic or appropriately authorized de-identified materials only. The PDF extraction stage sends the uploaded document and image crops to OpenAI. Output validation is limited to implemented checks; it cannot guarantee pedagogical suitability or extraction accuracy. Educator review is essential. Do not upload confidential child records. Original screening forms, credentials and private model files are excluded from this repository. A public demo should restrict inputs to safe examples.

## Technologies

Python, Streamlit, OpenAI, Hugging Face Transformers, PyTorch, PyMuPDF, scikit-learn and JSON Schema.
