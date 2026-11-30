"""
Diabetes 30-day readmission risk: Streamlit app (DATA 230 final project)

Run from the repo folder:   streamlit run app.py

Uses the XGBoost model from notebooks/xgboost_amy.ipynb (models/model.json) and
SHAP to explain each prediction (same method as notebooks/shap_melody.ipynb).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
FIGURES = ROOT / 'figures'

st.set_page_config(page_title='Readmission Risk', page_icon='🏥', layout='wide')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']

# ---------------------------------------------------------------------------
# Labels (same as the SHAP notebook)
# ---------------------------------------------------------------------------
LABELS = {
    'race': 'Race', 'gender': 'Gender', 'admission_type': 'Admission type',
    'discharge_disposition': 'Discharge destination', 'admission_source': 'Admission source',
    'time_in_hospital': 'Length of stay (days)', 'payer_code': 'Payer (insurance)',
    'medical_specialty': 'Admitting specialty', 'num_lab_procedures': 'Lab procedures',
    'num_procedures': 'Procedures (non-lab)', 'num_medications': 'Medications given',
    'number_outpatient': 'Outpatient visits (prior year)', 'number_emergency': 'Emergency visits (prior year)',
    'number_inpatient': 'Inpatient visits (prior year)', 'number_diagnoses': 'Diagnoses recorded',
    'max_glu_serum': 'Max glucose serum', 'A1Cresult': 'A1C result', 'metformin': 'Metformin',
    'repaglinide': 'Repaglinide', 'glimepiride': 'Glimepiride', 'glipizide': 'Glipizide',
    'glyburide': 'Glyburide', 'pioglitazone': 'Pioglitazone', 'rosiglitazone': 'Rosiglitazone',
    'insulin': 'Insulin', 'change': 'Medication changed', 'diabetesMed': 'On diabetes medication',
    'diag_1_group': 'Primary diagnosis', 'num_med_changes': 'Number of medication changes',
    'diag_2_group': 'Secondary diagnosis', 'diag_3_group': 'Third diagnosis', 'age_num': 'Age',
}
DISCHARGE_SHORT = {
    'Discharged to home': 'Home',
    'Discharged/transferred to SNF': 'Skilled nursing facility (SNF)',
    'Discharged/transferred to another rehab fac including rehab units of a hospital .': 'Rehab facility',
    'Discharged/transferred to another short term hospital': 'Another short-term hospital',
    'Discharged/transferred to another type of inpatient care institution': 'Other inpatient institution',
    'Discharged/transferred to home with home health service': 'Home with home health service',
    'Other': 'Other', 'Unknown': 'Unknown',
}
DISCHARGE_LONG = {short: long for long, short in DISCHARGE_SHORT.items()}
AGE_GROUPS = {f'{a - 5}–{a + 5}': a for a in range(5, 100, 10)}   # age_num is the middle of each 10-year group


# ---------------------------------------------------------------------------
# Load model, data and SHAP explainer once
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    info = json.load(open(ROOT / 'models' / 'model_info.json'))
    model = XGBClassifier()
    model.load_model(ROOT / 'models' / 'model.json')
    explainer = shap.TreeExplainer(model)
    return model, info, explainer


@st.cache_data
def load_data():
    train = pd.read_csv(ROOT / 'data' / 'train.csv')
    test = pd.read_csv(ROOT / 'data' / 'test.csv')
    predictions = pd.read_csv(ROOT / 'data' / 'predictions_shap.csv')
    metrics = pd.read_csv(ROOT / 'data' / 'model_metrics.csv')
    return train, test, predictions, metrics


model, info, explainer = load_model()
train, test, predictions, metrics = load_data()
FEATURES = info['features']
CATEGORIES = info['categories']
THRESHOLD = info['threshold']


def prepare(df):
    """Same preparation as the XGBoost notebook: fixed column order and categories."""
    X = df[FEATURES].copy()
    for col, cats in CATEGORIES.items():
        X[col] = pd.Categorical(X[col], categories=cats)
    return X


def typical_patient():
    """Most common value (categorical) or median (numeric) of each feature in the training data."""
    row = {}
    for col in FEATURES:
        if col in CATEGORIES:
            row[col] = train[col].mode()[0]
        else:
            row[col] = int(train[col].median())
    return row


def explain(X_row):
    """Risk score and SHAP explanation for one patient (one-row DataFrame)."""
    risk = float(model.predict_proba(X_row)[0, 1])
    sv = explainer(X_row)
    return risk, sv.values[0], float(np.ravel(sv.base_values)[0])


def waterfall_figure(X_row, values, base):
    display = X_row.iloc[0].astype(object).copy()
    display['discharge_disposition'] = DISCHARGE_SHORT.get(display['discharge_disposition'], display['discharge_disposition'])
    for col in ('change', 'diabetesMed'):
        display[col] = 'Yes' if display[col] == 1 else 'No'
    explanation = shap.Explanation(values=values, base_values=base, data=display.values,
                                   display_data=display.values, feature_names=[LABELS[c] for c in FEATURES])
    plt.figure()
    shap.plots.waterfall(explanation, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5.5)
    return fig


def show_result(X_row, actual=None):
    risk, values, base = explain(X_row)
    percentile = (predictions['predicted_probability'] < risk).mean() * 100
    flagged = risk >= THRESHOLD

    c1, c2, c3 = st.columns(3)
    c1.metric('Risk score', f'{risk:.2f}', help=f'Patients at or above {THRESHOLD:.2f} are flagged for follow-up.')
    c2.metric('Higher than', f'{percentile:.0f}% of test patients')
    if flagged:
        c3.error('🔴 HIGH RISK: flag for follow-up')
    else:
        c3.success('🟢 Not flagged')
    if actual is not None:
        st.caption(f"Actual outcome for this test patient: **{'readmitted within 30 days' if actual == 1 else 'not readmitted within 30 days'}**")

    left, right = st.columns([1.4, 1])
    with left:
        st.markdown('**Why this score?** (SHAP: red bars raise the risk, blue bars lower it)')
        st.pyplot(waterfall_figure(X_row, values, base), clear_figure=True)
    with right:
        order = np.argsort(-values)
        raises = [i for i in order if values[i] > 0][:3]
        lowers = [i for i in order[::-1] if values[i] < 0][:3]
        st.markdown('**Top reasons the risk is higher**')
        for i in raises:
            st.markdown(f'- {LABELS[FEATURES[i]]} (+{values[i]:.2f})')
        st.markdown('**Top reasons the risk is lower**')
        for i in lowers:
            st.markdown(f'- {LABELS[FEATURES[i]]} ({values[i]:.2f})')
        st.caption('SHAP values are in log-odds: bigger numbers mean a stronger push. '
                   'They add up to the score, starting from the model average.')


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title('🏥 Diabetes Patient Readmission Risk')
st.write('Predicts whether a diabetic patient will be **readmitted within 30 days** of discharge, '
         'and explains **why** using SHAP. Model: XGBoost trained on the UCI Diabetes 130-US Hospitals data.')

tab_calc, tab_lookup, tab_model, tab_drivers = st.tabs(
    ['Risk calculator', 'Look up a test patient', 'Model performance', 'What drives risk'])

# --- Tab 1: risk calculator -------------------------------------------------
with tab_calc:
    st.write('Enter a patient\'s details in the sidebar. Fields you don\'t change keep the most common value in the data.')
    p = typical_patient()

    with st.sidebar:
        st.header('Patient details')
        st.caption('Used by the **Risk calculator** tab.')
        st.subheader('About the patient')
        p['age_num'] = AGE_GROUPS[st.selectbox('Age group', list(AGE_GROUPS), index=list(AGE_GROUPS.values()).index(p['age_num']))]
        p['gender'] = st.radio('Gender', CATEGORIES['gender'], index=CATEGORIES['gender'].index(p['gender']), horizontal=True)
        p['race'] = st.selectbox('Race', CATEGORIES['race'], index=CATEGORIES['race'].index(p['race']))

        st.subheader('Prior year')
        p['number_inpatient'] = st.slider('Inpatient visits', 0, 12, p['number_inpatient'])
        p['number_emergency'] = st.slider('Emergency visits', 0, 20, p['number_emergency'])
        p['number_outpatient'] = st.slider('Outpatient visits', 0, 20, p['number_outpatient'])

        st.subheader('This hospital stay')
        discharge_options = [DISCHARGE_SHORT[c] for c in CATEGORIES['discharge_disposition']]
        choice = st.selectbox('Discharge destination', discharge_options,
                              index=discharge_options.index(DISCHARGE_SHORT[p['discharge_disposition']]))
        p['discharge_disposition'] = DISCHARGE_LONG[choice]
        p['admission_type'] = st.selectbox('Admission type', CATEGORIES['admission_type'],
                                           index=CATEGORIES['admission_type'].index(p['admission_type']))
        p['diag_1_group'] = st.selectbox('Primary diagnosis', CATEGORIES['diag_1_group'],
                                         index=CATEGORIES['diag_1_group'].index(p['diag_1_group']))
        p['time_in_hospital'] = st.slider('Length of stay (days)', 1, 14, p['time_in_hospital'])
        p['number_diagnoses'] = st.slider('Diagnoses recorded', 1, 16, p['number_diagnoses'])
        p['num_medications'] = st.slider('Medications given', 1, 80, p['num_medications'])
        p['num_lab_procedures'] = st.slider('Lab procedures', 1, 132, p['num_lab_procedures'])

        with st.expander('Diabetes care'):
            p['A1Cresult'] = st.selectbox('A1C result', CATEGORIES['A1Cresult'], index=CATEGORIES['A1Cresult'].index(p['A1Cresult']))
            p['insulin'] = st.selectbox('Insulin', CATEGORIES['insulin'], index=CATEGORIES['insulin'].index(p['insulin']))
            p['diabetesMed'] = int(st.checkbox('On diabetes medication', value=bool(p['diabetesMed'])))
            p['change'] = int(st.checkbox('Medication changed during stay', value=bool(p['change'])))

        with st.expander('More fields'):
            p['payer_code'] = st.selectbox('Payer (insurance)', CATEGORIES['payer_code'], index=CATEGORIES['payer_code'].index(p['payer_code']))
            p['medical_specialty'] = st.selectbox('Admitting specialty', CATEGORIES['medical_specialty'],
                                                  index=CATEGORIES['medical_specialty'].index(p['medical_specialty']))
            p['admission_source'] = st.selectbox('Admission source', CATEGORIES['admission_source'],
                                                 index=CATEGORIES['admission_source'].index(p['admission_source']))
            p['num_procedures'] = st.slider('Procedures (non-lab)', 0, 6, p['num_procedures'])

    show_result(prepare(pd.DataFrame([p])))

# --- Tab 2: look up a real test patient --------------------------------------
with tab_lookup:
    st.write('Pick a real patient from the test set (patients the model never saw during training).')
    group = st.radio('Show', ['Highest risk scores', 'Flagged and actually readmitted', 'Missed (readmitted but not flagged)'],
                     horizontal=True)
    if group == 'Highest risk scores':
        pool = predictions.sort_values('predicted_probability', ascending=False)
    elif group == 'Flagged and actually readmitted':
        pool = predictions[(predictions['predicted_class'] == 1) & (predictions['readmitted_30'] == 1)]
        pool = pool.sort_values('predicted_probability', ascending=False)
    else:
        pool = predictions[(predictions['predicted_class'] == 0) & (predictions['readmitted_30'] == 1)]
        pool = pool.sort_values('predicted_probability')
    pool = pool.head(50)
    row_id = st.selectbox('Patient (row_id, risk score)', pool['row_id'],
                          format_func=lambda r: f"{r}  (risk {pool.loc[pool['row_id'] == r, 'predicted_probability'].iloc[0]:.2f})")
    patient = test[test['row_id'] == row_id]
    actual = int(predictions.loc[predictions['row_id'] == row_id, 'readmitted_30'].iloc[0])
    show_result(prepare(patient), actual=actual)

# --- Tab 3: model performance -------------------------------------------------
with tab_model:
    st.write('How well the model does on the 13,996 test patients. Logistic Regression is the simple baseline.')
    table = metrics.pivot(index='metric', columns='model', values='value')
    order = ['Recall', 'Precision', 'PR-AUC', 'ROC-AUC', 'F1', 'Patients flagged (%)', 'Readmitted found', 'False alarms', 'Threshold']
    table = table.reindex([m for m in order if m in table.index])
    st.dataframe(table.style.format('{:.3f}').format('{:,.0f}', subset=pd.IndexSlice[['Readmitted found', 'False alarms'], :])
                 .format('{:.1f}', subset=pd.IndexSlice[['Patients flagged (%)'], :]), width='stretch')
    st.caption('Only about 9% of patients are readmitted, so accuracy is misleading. Recall = share of readmitted patients the model catches; '
               'precision = share of flagged patients who really come back.')

    figures = [('fig22_model_comparison.png', 'Model comparison'), ('fig23_cumulative_gains.png', 'Cumulative gains'),
               ('fig17_roc_curve.png', 'ROC curve'), ('fig18_pr_curve.png', 'Precision-Recall curve'),
               ('fig19_confusion_matrix.png', 'Confusion matrix'), ('fig20_risk_groups.png', 'Risk groups')]
    for i in range(0, len(figures), 2):
        cols = st.columns(2)
        for col, (name, title) in zip(cols, figures[i:i + 2]):
            if (FIGURES / name).exists():
                col.markdown(f'**{title}**')
                col.image(str(FIGURES / name), width='stretch')

# --- Tab 4: what drives risk overall -------------------------------------------
with tab_drivers:
    st.write('Which features drive the model across all test patients (SHAP).')
    for name in ['fig24_shap_importance.png', 'fig27_shap_top_drivers.png', 'fig25_shap_beeswarm.png']:
        if (FIGURES / name).exists():
            st.image(str(FIGURES / name), width='stretch')
    st.info('**Takeaway:** discharge destination and prior inpatient visits drive the risk most. Patients sent to a rehab facility '
            'or another inpatient institution, and patients with repeat admissions in the past year, are the clearest group '
            'for follow-up calls and discharge planning.')
