
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import json
from pathlib import Path

# PAGE SETUP
st.set_page_config(page_title="Financial Distress Model", layout="centered")
st.title("Financial Distress Model")
st.caption("Estimating the probability of a stock price decline of at least 40% over three years")

# LOAD DATA AND MODEL
folder = Path(__file__).parent
df = pd.read_csv(folder / "dashboard_data.csv")
model = joblib.load(folder / "logistic_model.pkl")
scaler = joblib.load(folder / "scaler.pkl")
features = list(joblib.load(folder / "features.pkl"))
threshold = joblib.load(folder / "threshold.pkl")

# HELPER FUNCTIONS
def predict(data):
    return model.predict_proba(scaler.transform(data[features]))[:, 1] * 100

def fmt(f, v):
    return f"{v:.2f}x" if f in ["Current_Ratio", "Asset_Turnover"] else f"{v:.1%}"

def period(row):
    return f"{int(row['Fiscal_Year'])}–{int(row['Fiscal_Year']) + 3}"

# PREPARE DATA
df["Risk"] = predict(df)
df["Company"] = df["Company_Name"] + " (" + df["Company_ID"].astype(str) + ")"
df = df.set_index("Company").sort_index()

names = {"ROA": "Return on Assets", "EBIT_to_Assets": "EBIT / Assets", "Retained_Earnings_to_Assets": "Retained Earnings / Assets", "Liabilities_to_Assets": "Liabilities / Assets", "Current_Ratio": "Current Ratio", "Working_Capital_to_Assets": "Working Capital / Assets", "Cash_Flow_to_Assets": "Cash Flow / Assets", "Asset_Turnover": "Asset Turnover"}

t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Risk Analysis", "Company Comparison", "Scenario Analysis", "Model Performance", "Concepts & Help", "Sources & AI", "Source Code"])

# TAB 1: RISK ANALYSIS
with t1:
    company = st.selectbox("Select Company", df.index)
    row = df.loc[company]
    st.caption(f"Prediction period: {period(row)}")
    st.subheader("Estimated Decline Risk")

    fig = go.Figure(go.Indicator(mode="gauge+number", value=row["Risk"], number={"suffix": "%", "valueformat": ".1f"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#334155"}, "steps": [{"range": [0, threshold*100], "color": "#86efac"}, {"range": [threshold*100, 100], "color": "#fca5a5"}]}))
    fig.update_layout(height=250, margin=dict(l=25, r=25, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    if row["Risk"] >= threshold*100:
        st.error("Above classification threshold")
    else:
        st.success("Below classification threshold")

    st.caption(f"Classification threshold: {threshold:.0%}")
    st.write(f"The model estimates a {row['Risk']:.1f}% probability of a stock price decline of at least 40% during {period(row)}.")

    st.subheader("Financial Health")
    groups = {"Profitability": ["ROA", "EBIT_to_Assets"], "Liquidity": ["Current_Ratio", "Working_Capital_to_Assets"], "Financial Structure": ["Liabilities_to_Assets", "Retained_Earnings_to_Assets"], "Efficiency & Cash Flow": ["Asset_Turnover", "Cash_Flow_to_Assets"]}

    for group, ratios in groups.items():
        st.markdown(f"**{group}**")
        for col, f in zip(st.columns(2), ratios):
            col.metric(names[f], fmt(f, row[f]))

    st.subheader("Key Risk Drivers")
    drivers = pd.DataFrame({"Ratio": [names[f] for f in features], "Contribution": scaler.transform(df.loc[[company], features])[0] * model.coef_[0]})
    drivers["Direction"] = drivers["Contribution"].apply(lambda x: "Increases" if x > 0 else "Reduces" if x < 0 else "Neutral")
    fig = px.bar(drivers.sort_values("Contribution"), x="Contribution", y="Ratio", orientation="h", color="Direction", color_discrete_map={"Increases": "#dc2626", "Reduces": "#16a34a", "Neutral": "#94a3b8"})
    fig.update_layout(height=350, showlegend=False, xaxis_title="Contribution to Log-Odds", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red indicates an increase in estimated risk and green indicates a decrease relative to the average financial ratios in the training dataset. These contributions are not percentage changes in probability.")

# TAB 2: COMPANY COMPARISON
with t2:
    a = st.selectbox("Company A", df.index)
    b = st.selectbox("Company B", df.index, index=1)
    c1, c2 = st.columns(2)
    c1.metric("Company A Risk", f"{df.loc[a, 'Risk']:.1f}%")
    c2.metric("Company B Risk", f"{df.loc[b, 'Risk']:.1f}%")
    c1.caption(period(df.loc[a]))
    c2.caption(period(df.loc[b]))

    difference = df.loc[a, "Risk"] - df.loc[b, "Risk"]
    st.metric("Risk Difference", f"{abs(difference):.1f} pp")
    st.write("Company A has higher estimated risk." if difference > 0 else "Company B has higher estimated risk." if difference < 0 else "Both companies have equal estimated risk.")

    st.subheader("Financial Ratio Comparison")
    comparison = pd.DataFrame({"Financial Ratio": [names[f] for f in features], "Company A": [fmt(f, df.loc[a, f]) for f in features], "Company B": [fmt(f, df.loc[b, f]) for f in features]})
    st.dataframe(comparison, hide_index=True, use_container_width=True)

    if df.loc[a, "Fiscal_Year"] != df.loc[b, "Fiscal_Year"]:
        st.warning("Companies have different financial reporting years.")

# TAB 3: SCENARIO ANALYSIS
with t3:
    st.write("Explore how hypothetical changes in financial ratios affect estimated risk.")
    company = st.selectbox("Select Company", df.index, key="scenario")
    adjusted = df.loc[[company], features].copy()
    st.caption(f"Prediction period: {period(df.loc[company])}")

    for f in features:
        m = 1 if f in ["Current_Ratio", "Asset_Turnover"] else 100
        unit = "x" if m == 1 else "%"
        adjusted.loc[company, f] = st.number_input(f"{names[f]} ({unit})", value=float(df.loc[company, f]*m), step=0.1, format="%.4f", key=f"{company}_{f}") / m

    original, revised = df.loc[company, "Risk"], predict(adjusted)[0]
    c1, c2 = st.columns(2)
    c1.metric("Original Risk", f"{original:.1f}%")
    c2.metric("Adjusted Risk", f"{revised:.1f}%", delta=f"{revised-original:+.1f} pp", delta_color="inverse")
    st.info("This is hypothetical sensitivity analysis. Changing ratios independently may create unrealistic financial scenarios and does not establish causation.")

# TAB 4: MODEL PERFORMANCE
with t4:
    st.header("Logistic Regression Results")
    st.caption("Performance on the historical testing dataset.")

    metrics = {"Accuracy": "60.34%", "Precision": "49.73%", "Recall": "59.33%", "F1 Score": "0.5411", "ROC-AUC": "0.6307", "Baseline Accuracy": "60.59%"}
    cols = st.columns(2)
    for i, (name, value) in enumerate(metrics.items()):
        cols[i % 2].metric(name, value)

    st.subheader("Model Interpretation")
    st.write("Our model identifies 59.33% of actual severe declines, while the baseline identifies none. However, our overall accuracy is slightly lower, and approximately half of our flagged observations are false positives.")

    st.subheader("Regression Coefficients")
    coefficients = pd.DataFrame({"Financial Ratio": [names[f] for f in features], "Coefficient": model.coef_[0]})
    st.dataframe(coefficients.sort_values("Coefficient", ascending=False).round(4), hide_index=True, use_container_width=True)
    st.write("Positive coefficients are associated with higher estimated risk, while negative coefficients are associated with lower estimated risk, holding other ratios constant.")
    st.caption("Coefficients measure changes in log-odds per one standard deviation increase in a financial ratio.")

    st.subheader("Conclusion")
    st.write("Financial ratios contain some predictive information about severe stock price declines. However, the model has modest predictive ability and should not be relied upon independently.")

# TAB 5: CONCEPTS AND HELP
with t5:
    st.markdown("""
    ### Objective
    Estimate the probability of a stock price declining by at least 40% over three years. Severe price decline is used as a proxy for financial distress, rather than directly predicting bankruptcy.

    ### Financial Ratios

    #### Profitability

    **Return on Assets = Net Income / Total Assets**

    Measures how effectively a company uses its assets to generate net income.

    **EBIT / Assets = EBIT / Total Assets**

    Measures a company's operating profitability relative to its total assets, before interest and taxes.

    #### Liquidity

    **Current Ratio = Current Assets / Current Liabilities**

    Measures a company's ability to meet its short-term financial obligations using its current assets.

    **Working Capital / Assets = (Current Assets − Current Liabilities) / Total Assets**

    Measures a company's net short-term financial resources relative to its total assets.

    #### Financial Structure

    **Liabilities / Assets = Total Liabilities / Total Assets**

    Measures the proportion of a company's assets financed through liabilities.

    **Retained Earnings / Assets = Retained Earnings / Total Assets**

    Measures accumulated profits retained within the company relative to its total assets.

    #### Efficiency and Cash Flow

    **Asset Turnover = Revenue / Total Assets**

    Measures how efficiently a company uses its assets to generate revenue.

    **Cash Flow / Assets = Operating Cash Flow / Total Assets**

    Measures a company's ability to generate cash from its operating activities relative to its total assets.

    ### Logistic Regression

    Logistic regression estimates the probability of an outcome with two possible classifications.

    **1:** Stock price declines by at least 40% over three years.

    **0:** Stock price does not decline by at least 40% over three years.

    The model learns from historical financial ratios and known stock price outcomes.

    ### Classification Threshold

    The 40% decline defines the outcome being predicted. The 30% probability threshold determines whether the model flags an observation as a predicted severe decline.

    We selected 30% because it produced the highest training F1 score among the thresholds tested.

    ### Evaluation Metrics

    **Accuracy:** Percentage of all correct classifications.

    **Precision:** Percentage of predicted declines that actually occurred.

    **Recall:** Percentage of actual severe declines correctly identified.

    **F1 Score:** A measure that balances precision and recall.

    **ROC-AUC:** Measures the model's ability to distinguish between declines and non-declines.

    **Baseline Accuracy:** Accuracy achieved by always predicting the majority class.

    ### Methodology

    1. Collect and clean annual Compustat financial data.
    2. Exclude financial and real estate companies.
    3. Calculate eight financial ratios.
    4. Adjust stock prices for stock splits and calculate three-year returns.
    5. Create the binary severe-decline variable.
    6. Split observations chronologically into training and testing datasets.
    7. Standardize financial ratios using training data.
    8. Train logistic regression, select a threshold and evaluate performance.

    ### Dataset Overview

    - Original observations: 110,397
    - Cleaned observations: 50,376
    - Modeling observations: 28,792
    - Unique modeling companies: 5,525
    - Training observations: 10,531
    - Testing observations: 7,506

    Training uses 2015–2017 observations. Testing begins in 2021. The intervening years are excluded to avoid overlapping outcome periods.

    ### Limitations

    - Severe stock price declines do not necessarily indicate bankruptcy.
    - Missing future stock prices may introduce selection bias.
    - Financial ratios may be correlated with one another.
    - Financial statement reporting delays may affect predictions.
    - Stock price returns exclude dividends.
    - Predicted probabilities have not been tested for calibration.
    - Threshold selection did not use a separate validation dataset.
    - The model has modest predictive ability.

    ### How to Use the App

    **Risk Analysis**

    Select a company to examine its estimated risk, financial ratios and key risk drivers.

    **Company Comparison**

    Select two companies to compare their estimated risks and financial ratios.

    **Scenario Analysis**

    Adjust financial ratios to explore hypothetical changes in estimated risk.

    **Model Performance**

    Review historical testing results and regression coefficients.

    **Source Code**

    View and download the original Python code used to develop the model and application.

    The dashboard uses each company's latest available financial observation in our dataset, not live market data. Some prediction periods may already have passed.
    """)

# TAB 6: SOURCES AND AI
with t6:
    st.markdown("""
    ### Data Source

    [WRDS Compustat](https://wrds-www.wharton.upenn.edu/)

    Compustat North America annual financial statement and stock price data were used to calculate financial ratios, construct the dependent variable and develop the logistic regression model.

    ### Academic Resources

    Boston University AC420 lecture materials covering financial ratios, logistic regression and classification metrics.

    ### Software and References

    The project uses [Google Colab](https://colab.research.google.com/), [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Scikit-learn](https://scikit-learn.org/), [Joblib](https://joblib.readthedocs.io/), [Plotly](https://plotly.com/python/), [GitHub](https://github.com/znensey/Project_AC420) and [Streamlit](https://streamlit.io/).

    ### AI Disclosure

    We used ChatGPT to assist with Python implementation, understanding technical concepts, debugging and dashboard development.

    **1. Matching Future Stock Prices**

    ChatGPT helped us understand how to align fiscal years and merge stock prices to calculate three-year returns for the same company.
    """)

    st.code("future_prices['Fiscal_Year'] = future_prices['Fiscal_Year'] - 3", language="python")

    st.markdown("""
    **2. Standardizing Financial Ratios**

    ChatGPT helped us understand how to standardize training and testing data without introducing data leakage. The scaler is fitted on training data and then applied to testing data.
    """)

    st.code("scaler = StandardScaler()\nX_train_scaled = scaler.fit_transform(X_train)\nX_test_scaled = scaler.transform(X_test)", language="python")

    st.markdown("""
    The code snippets above illustrate the technical operations discussed.

    **3. Dashboard Development**

    ChatGPT assisted with creating and refining the Streamlit dashboard, including generating application code, implementing interactive features, organizing tabs, formatting visualizations and improving the layout for desktop and mobile users.

    AI assistance helped translate our financial analysis and logistic regression model into an interactive application.
    """)

# TAB 7: SOURCE CODE
with t7:
    st.subheader("Streamlit Application Code")
    code = Path(__file__).read_text(encoding="utf-8")
    st.download_button("Download Streamlit Code", code, file_name=Path(__file__).name)
    st.code(code, language="python")

    st.subheader("Colab Research Code")
    notebook_file = folder / "final_AC420_Project (1).ipynb"

    if notebook_file.exists():
        notebook = json.loads(notebook_file.read_text(encoding="utf-8"))
        st.download_button("Download Colab Notebook", notebook_file.read_bytes(), file_name=notebook_file.name)
        st.code("\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"), language="python")
    else:
        st.warning("Colab notebook not found.")
