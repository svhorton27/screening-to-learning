"""Product-facing PDF workflow. Configure credentials on the server, not in the UI."""
import json
from html import escape
from pathlib import Path

import streamlit as st

import pipeline as p
from settings import get_setting, model_directory

st.set_page_config(page_title='Screening to Learning', page_icon='🌱', layout='centered')
st.title('Screening to Learning')
st.write('Upload a completed screening sheet to receive a learning activity based on its recorded results.')
st.caption('BRIGANCE three-year-old form · Ages 36–47 months · Number concepts: two, three and five')


@st.cache_resource
def saved_model(path, inference_version='one-correction-v1'):
    return p.RecommendationModel(path)


@st.cache_resource
def framework():
    return p.build_corpus(p.BASE_DIR / 'data/elof_framework.pdf')


def apply_attempts(result, bundle):
    final = bundle['attempts'][-1]
    result.update(answer=final['answer'], checks=final['checks'], raw=final['raw'],
                  completed=final['completed'], **bundle)


key = get_setting('OPENAI_API_KEY')
model_path = model_directory()
diagnostics = str(get_setting('SHOW_DIAGNOSTICS', 'false')).lower() == 'true'
ready = bool(key)
setup_code = None
try:
    p.model_metadata(model_path)
except (ValueError, OSError, TypeError):
    ready = False
    setup_code = 'saved-model-configuration'
if not key:
    setup_code = 'extraction-service-configuration'
if not ready:
    st.info('The service is not fully configured yet. Please contact the application owner.')
    if diagnostics:
        st.caption('Owner setup reference: ' + str(setup_code))

upload = st.file_uploader('Completed three-year-old screening sheet', type=['pdf'],
    help='Use the single-page BRIGANCE three-year-old data sheet. Its PDF is sent to OpenAI to read the three number-concept results.')
data = upload.getvalue() if upload else None
valid_pdf = False
if data:
    try:
        preview = p.pdf_preview(data)
        valid_pdf = True
        with st.expander('Preview your sheet'):
            st.image(preview, width='stretch')
    except ValueError as error:
        st.warning(str(error))

# A new upload invalidates any old result. Credentials never enter session-state payloads.
fingerprint = p.document_hash(data) if data else None
old = st.session_state.get('result')
if old and (old['fingerprint'] != fingerprint or old['model_path'] != model_path):
    st.session_state.pop('result', None)

if st.button('Get learning activity', type='primary', disabled=not (ready and valid_pdf)):
    st.session_state.pop('result', None)
    stage = 'saved-model-loading'
    try:
        with st.spinner('Preparing your learning activity…'):
            model = saved_model(model_path, 'one-correction-v1')
            stage = 'pdf-reading'
            extraction = p.extract_pdf(data, key)
            issues = p.extraction_issues(extraction)
            result = {'fingerprint': fingerprint, 'model_path': model_path,
                      'extraction': extraction, 'issues': issues}
            if not issues:
                stage = 'guidance-retrieval'
                passages = p.retrieve(extraction, framework())
                stage = 'recommendation-generation'
                bundle = p.recommend_with_one_correction(model, extraction, passages)
                result.update(passages=passages, run_id=model.metadata['run_id'])
                apply_attempts(result, bundle)
            st.session_state['result'] = result
    except Exception as error:
        # Report the failing stage without exposing keys, raw API errors or child records.
        if stage == 'pdf-reading':
            st.error('We could not read the screening results from this sheet. No activity was generated.')
        elif stage == 'saved-model-loading':
            st.error('The recommendation service is unavailable. Please contact the application owner.')
        else:
            st.error('We could not complete the learning activity. No recommendation was displayed.')
        st.caption('Support reference: ' + stage + ' / ' + type(error).__name__)
        if diagnostics and isinstance(error, p.PDFExtractionError):
            st.info(str(error))

result = st.session_state.get('result')
if result:
    st.divider()
    if result['issues']:
        st.warning('The screening record needs clarification before an activity can be generated.')
        for issue in result['issues']:
            st.write(issue)
    else:
        answer = result['answer']
        accepted = bool(result['checks']) and all(row['passed'] for row in result['checks'])
        st.subheader('Learning activity')
        if not accepted:
            st.warning('An activity could not be confirmed against the recorded results, so it has not been displayed.')
            if result.get('correction_attempted'):
                st.write('The initial response and one correction attempt did not produce an accepted activity. No activity has been substituted.')
            else:
                st.write('The response failed an evidence or response-format check.')
                if st.button('Try one correction', key='correct_existing_result'):
                    # Reuse this session's evidence; this path never calls extract_pdf.
                    with st.spinner('Asking the same fine-tuned model to correct its response…'):
                        try:
                            model = saved_model(model_path, 'one-correction-v1')
                            bundle = p.recommend_with_one_correction(model, result['extraction'],
                                result['passages'], initial_raw=result['raw'],
                                initial_completed=result.get('completed', True))
                            apply_attempts(result, bundle)
                            st.session_state['result'] = result
                            st.rerun()
                        except Exception as error:
                            st.error('The correction service could not run. No activity was displayed.')
                            st.caption('Support reference: correction / ' + type(error).__name__)
        elif answer['decision'] == 'suggestion':
            # Escape model output before inserting it into the presentation markup.
            display = {field: escape(str(answer[field])) for field in
                ('learning_focus', 'activity', 'observation_prompt',
                 'screening_evidence', 'elof_goal_id', 'source_page')}
            st.markdown(f"""
<style>
.learning-card {{
  border: 1px solid #d5e3dc; border-top: 4px solid #23765e;
  border-radius: 16px; background: #ffffff; color: #203c32;
  padding: 28px 30px; margin: 8px 0 24px;
  box-shadow: 0 6px 24px rgba(26, 61, 47, .045);
}}
.learning-card .eyebrow {{
  font-size: .73rem; font-weight: 700; letter-spacing: .11em;
  text-transform: uppercase; color: #527568; margin: 0 0 10px;
}}
.learning-card h3 {{
  font-size: 1.7rem; line-height: 1.25; color: #173c2e;
  margin: 0 0 24px; padding: 0; font-weight: 700;
}}
.learning-card .section-label {{
  font-size: .85rem; font-weight: 700; color: #214f3e;
  margin: 0 0 7px;
}}
.learning-card .body-copy {{
  font-size: 1rem; line-height: 1.75; margin: 0; color: #314b40;
  white-space: pre-line; overflow-wrap: anywhere;
}}
.learning-card .observation {{
  background: #f0f6f2; border-radius: 10px; padding: 18px 20px;
  margin: 22px 0;
}}
.learning-card .evidence {{
  border-top: 1px solid #e3ebe6; padding-top: 18px;
}}
.learning-card .reference {{
  color: #61756b; font-size: .8rem; line-height: 1.6;
  margin: 16px 0 0;
}}
@media (max-width: 600px) {{
  .learning-card {{ padding: 22px 20px; }}
  .learning-card h3 {{ font-size: 1.4rem; }}
}}
</style>
<section class="learning-card" aria-label="Recommended learning activity">
  <p class="eyebrow">Recommended practice</p>
  <h3>{display['learning_focus']}</h3>
  <p class="section-label">Try this activity</p>
  <p class="body-copy">{display['activity']}</p>
  <div class="observation">
    <p class="section-label">What to observe</p>
    <p class="body-copy">{display['observation_prompt']}</p>
  </div>
  <div class="evidence">
    <p class="section-label">Why this activity was selected</p>
    <p class="body-copy">{display['screening_evidence']}</p>
  </div>
  <p class="reference">Aligned with ELOF {display['elof_goal_id']} &middot; Framework PDF, page {display['source_page']}</p>
</section>
""", unsafe_allow_html=True)
        elif answer['decision'] == 'no_priority_identified':
            st.info('All three number-concept items were recorded as demonstrated. No practice focus was identified within these skills.')
        else:
            st.info('The recorded results need clarification before a practice focus can be selected.')
    with st.expander('Screening results used'):
        st.write('Recorded age: ' + str(result['extraction']['age_months']) + ' months')
        st.dataframe([{'Skill': p.ITEMS[item]['label'], 'Recorded result': value['status'].replace('_', ' ')}
            for item, value in result['extraction']['items'].items()], hide_index=True, width='stretch')
    if diagnostics and 'checks' in result:
        with st.expander('Owner diagnostics and evaluation evidence'):
            st.caption('Fine-tuned run: ' + result['run_id'])
            attempts = result.get('attempts') or [{'kind': 'initial', 'checks': result['checks'],
                'raw': result['raw'], 'accepted': accepted}]
            for i, attempt in enumerate(attempts, 1):
                st.markdown(f"**Attempt {i}: {attempt['kind']} · {'Passed implemented checks' if attempt['accepted'] else 'Withheld'}**")
                st.dataframe(attempt['checks'], hide_index=True, width='stretch')
                st.code(attempt['raw'], language='json')
            if result.get('correction_error_type'):
                st.caption('Correction could not finish: ' + result['correction_error_type'])
            st.json(result['passages'])
            payload = {k: v for k,v in result.items() if k != 'model_path'}
            st.download_button('Download evaluation evidence', json.dumps(payload, indent=2),
                file_name='screening_evaluation.json', mime='application/json')

st.caption('Learning suggestions support practice with these three skills. They do not diagnose development. Automatic checks cannot establish that every extraction or activity is correct.')
