
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import json

# Page setup
st.set_page_config(page_title="Financial Distress Analytics", layout="centered")
st.title("Financial Distress Analytics")
st.caption("Estimating the probability of a 40% stock price decline over three years")

# Load saved data and model
df = pd.read_csv("dashboard_data.csv")
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")
features = list(joblib.load("features.pkl"))
threshold = joblib.load("threshold.pkl")

# Function to calculate predicted risk
def predict(data):
    return model.predict_proba(scaler.transform(data[features]))[:, 1] * 100

df["Risk"] = predict(df)
df["Company"] = df["Company_Name"] + " (" + df["Company_ID"].astype(str) + ")"
df = df.set_index("Company").sort_index()

# Financial ratio names
names = dict(zip(features, ["Return on Assets", "EBIT / Assets", "Retained Earnings / Assets", "Liabilities / Assets", "Current Ratio", "Working Capital / Assets", "Cash Flow / Assets", "Asset Turnover"]))

# Format ratios as percentages or multiples
def fmt(f, value):
    return f"{value:.2f}x" if f in ["Current_Ratio", "Asset_Turnover"] else f"{value:.1%}"

# Display prediction period
def period(row):
    return f"{int(row['Fiscal_Year'])} to {int(row['Fiscal_Year']) + 3}"

# Create tabs
t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Dashboard", "Compare", "What-If", "Performance", "Concepts & Help", "Sources & AI", "Source Code"])

# TAB 1: COMPANY DASHBOARD
with t1:
    company = st.selectbox("Select Company", df.index)
    row = df.loc[company]
    st.write("Prediction period:", period(row))

    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=row["Risk"],
        number={"suffix": "%", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#64748b"},
               "steps": [{"range": [0, threshold*100], "color": "#22c55e"},
                         {"range": [threshold*100, 100], "color": "#ef4444"}]}
    ))
    fig.update_layout(height=280, margin=dict(l=25, r=25, t=25, b=10))
    st.plotly_chart(fig, use_container_width=True)

    if row["Risk"] >= threshold*100:
        st.error("Above classification threshold")
    else:
        st.success("Below classification threshold")

    st.write(f"The model estimates a {row['Risk']:.1f}% probability of a stock price decline of at least 40% over {period(row)}.")
    st.caption(f"Classification threshold: {threshold:.0%}")

    # Group financial ratios by concept
    st.subheader("Financial Health Overview")

    groups = {
        "Profitability": ["ROA", "EBIT_to_Assets"],
        "Liquidity": ["Current_Ratio", "Working_Capital_to_Assets"],
        "Financial Structure": ["Liabilities_to_Assets", "Retained_Earnings_to_Assets"],
        "Efficiency and Cash Flow": ["Asset_Turnover", "Cash_Flow_to_Assets"]
    }

    for group, ratios in groups.items():
        st.markdown(f"**{group}**")
        cols = st.columns(2)
        for col, f in zip(cols, ratios):
            col.metric(names[f], fmt(f, row[f]))

    # Calculate contributions to predicted log-odds
    st.subheader("Key Risk Drivers")
    scaled = scaler.transform(df.loc[[company], features])[0]
    drivers = pd.DataFrame({"Ratio": list(names.values()), "Contribution": scaled * model.coef_[0]})
    drivers["Direction"] = drivers["Contribution"].apply(lambda x: "Increases risk" if x > 0 else "Reduces risk")

    fig = px.bar(drivers.sort_values("Contribution"), x="Contribution", y="Ratio", orientation="h", color="Direction", color_discrete_map={"Increases risk": "#ef4444", "Reduces risk": "#22c55e"})
    fig.update_layout(height=400, showlegend=False, xaxis_title="Contribution to Log-Odds", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red increases risk and green reduces risk relative to training-average financial ratios.")

# TAB 2: COMPANY COMPARISON
with t2:
    st.header("Compare Companies")

    a = st.selectbox("Company A", df.index)
    b = st.selectbox("Company B", df.index, index=1)

    c1, c2 = st.columns(2)
    c1.metric("Company A Risk", f"{df.loc[a, 'Risk']:.1f}%")
    c2.metric("Company B Risk", f"{df.loc[b, 'Risk']:.1f}%")
    c1.caption(period(df.loc[a]))
    c2.caption(period(df.loc[b]))

    difference = df.loc[a, "Risk"] - df.loc[b, "Risk"]
    st.metric("Risk Difference", f"{abs(difference):.1f} pp")

    if difference > 0:
        st.write("Company A has higher estimated risk.")
    elif difference < 0:
        st.write("Company B has higher estimated risk.")
    else:
        st.write("Both companies have the same estimated risk.")

    comparison = pd.DataFrame({
        "Financial Ratio": list(names.values()),
        "Company A": [fmt(f, df.loc[a, f]) for f in features],
        "Company B": [fmt(f, df.loc[b, f]) for f in features]
    })

    st.dataframe(comparison, hide_index=True, use_container_width=True)

    if df.loc[a, "Fiscal_Year"] != df.loc[b, "Fiscal_Year"]:
        st.warning("These companies have different financial reporting years.")

# TAB 3: WHAT-IF ANALYSIS
with t3:
    st.header("What-If Analysis")
    st.write("Change financial ratios to see how the model's estimated risk responds.")

    company = st.selectbox("Select Company", df.index, key="scenario")
    original = df.loc[company]
    adjusted = df.loc[[company], features].copy()

    # Allow users to change each financial ratio
    for f in features:
        multiplier = 1 if f in ["Current_Ratio", "Asset_Turnover"] else 100
        unit = "x" if multiplier == 1 else "%"
        adjusted.loc[company, f] = st.number_input(
            f"{names[f]} ({unit})",
            value=float(original[f] * multiplier),
            step=0.1,
            format="%.4f",
            key=f"{company}_{f}"
        ) / multiplier

    new_risk = predict(adjusted)[0]

    c1, c2 = st.columns(2)
    c1.metric("Original Risk", f"{original['Risk']:.1f}%")
    c2.metric("Adjusted Risk", f"{new_risk:.1f}%")

    st.metric("Change in Risk", f"{new_risk - original['Risk']:+.1f} pp")
    st.caption(f"Prediction period: {period(original)}")
    st.info("This is a hypothetical sensitivity analysis. Changing ratios independently may not represent a realistic financial situation or establish causation.")

# TAB 4: MODEL PERFORMANCE
with t4:
    st.header("Logistic Regression Performance")

    metrics = {
        "Accuracy": "60.34%",
        "Precision": "49.73%",
        "Recall": "59.33%",
        "F1 Score": "0.5411",
        "ROC-AUC": "0.6307",
        "Baseline Accuracy": "60.59%"
    }

    cols = st.columns(2)
    for i, (name, value) in enumerate(metrics.items()):
        cols[i % 2].metric(name, value)

    st.write("Our model identifies 59.33% of actual severe declines, while the baseline identifies none. However, the model has slightly lower overall accuracy.")

    st.subheader("Regression Coefficients")

    coefficients = pd.DataFrame({"Financial Ratio": list(names.values()), "Coefficient": model.coef_[0]})
    st.dataframe(coefficients.sort_values("Coefficient", ascending=False).round(4), hide_index=True, use_container_width=True)

    st.write("Positive coefficients increase estimated risk, while negative coefficients decrease it, holding other ratios constant.")
    st.caption("Coefficients measure changes in log-odds for a one-standard-deviation increase in a financial ratio.")

    st.subheader("Conclusion")
    st.write("Financial ratios contain some predictive information, but the model has modest predictive ability and should not be used independently to make investment decisions.")

# TAB 5: FINANCIAL CONCEPTS AND HELP
with t5:
    st.header("Financial Concepts and Help")

    st.markdown("""
    ### Research Objective

    Our model estimates the probability that a company's stock price
    will decline by at least 40% over three years.

    We use severe stock price declines as a proxy for financial
    distress rather than directly predicting bankruptcy.

    ### Financial Ratios

    **Return on Assets (ROA)**

    Net Income / Total Assets

    Measures how efficiently a company generates profit from its assets.

    **EBIT / Assets**

    EBIT / Total Assets

    Measures operating profitability before interest and taxes.

    **Retained Earnings / Assets**

    Retained Earnings / Total Assets

    Measures accumulated retained earnings relative to company assets.

    **Liabilities / Assets**

    Total Liabilities / Total Assets

    Measures the proportion of assets financed by liabilities.

    **Current Ratio**

    Current Assets / Current Liabilities

    Measures the ability to meet short-term financial obligations.

    **Working Capital / Assets**

    (Current Assets - Current Liabilities) / Total Assets

    Measures the company's short-term financial position relative to assets.

    **Cash Flow / Assets**

    Operating Cash Flow / Total Assets

    Measures the ability to generate operating cash flow from assets.

    **Asset Turnover**

    Revenue / Total Assets

    Measures how efficiently assets generate revenue.

    ### Logistic Regression

    Logistic regression estimates the probability of a binary outcome.

    - 1: Stock price declined by at least 40% over three years.
    - 0: Stock price did not decline by at least 40%.

    ### Classification Threshold

    Our classification threshold is 30%.

    Probabilities of 30% or higher are classified as predicted severe declines.
    Probabilities below 30% are classified as predicted non-declines.

    We selected this threshold because it produced the highest
    F1 score among the thresholds tested on training data.

    The 30% probability threshold is different from the 40%
    stock price decline used to define the outcome.

    ### Regression Coefficients

    Coefficients describe how each financial ratio relates to
    estimated risk, holding the other ratios constant.

    Positive coefficients increase predicted log-odds, while
    negative coefficients decrease predicted log-odds.

    ### Evaluation Metrics

    - **Accuracy:** Percentage of all correct classifications.
    - **Precision:** Percentage of predicted declines that actually occurred.
    - **Recall:** Percentage of actual declines correctly identified.
    - **F1 Score:** Balance between precision and recall.
    - **ROC-AUC:** Ability to distinguish declines from non-declines.
    - **Baseline Accuracy:** Accuracy from always predicting the majority class.

    ### Research Methodology

    1. Obtain annual financial data from Compustat.
    2. Clean missing financial information and exclude financial and real estate companies.
    3. Calculate eight financial ratios.
    4. Adjust stock prices for stock splits.
    5. Calculate three-year stock price returns.
    6. Create the binary severe-decline variable.
    7. Train on 2015–2017 observations and test on 2021 onward observations with known outcomes.
    8. Standardize ratios using training data.
    9. Train logistic regression and select the classification threshold.
    10. Evaluate performance on the testing dataset.

    ### Dataset

    - Original observations: 110,397
    - Cleaned observations: 50,376
    - Modeling observations: 28,792
    - Unique modeling companies: 5,525
    - Training observations: 10,531
    - Testing observations: 7,506

    ### Limitations

    - Severe stock price declines do not necessarily indicate bankruptcy.
    - The model has modest predictive ability.
    - Missing future stock prices may introduce selection bias.
    - Financial ratios may be correlated with each other.
    - Financial statements may become available after fiscal year-end.
    - Stock price returns exclude dividends.
    - Predicted probabilities have not been tested for calibration.
    - The classification threshold was selected without a separate validation dataset.
    - Dashboard financial information may be outdated.

    ### How to Use the App

    **Dashboard:** Select a company to view its estimated risk,
    financial ratios and key risk drivers.

    **Compare:** Select two companies to compare financial health
    and estimated risk.

    **What-If:** Adjust financial ratios to explore hypothetical
    changes in estimated risk.

    **Performance:** Review how well the model performed on
    historical testing data.

    The dashboard uses each company's latest available financial
    observation in our dataset, not live market data.
    """)

# TAB 6: SOURCES AND AI DISCLOSURE
with t6:
    st.header("Sources and AI Disclosure")

    st.markdown("""
    ### Data Source

    [Wharton Research Data Services (WRDS)](https://wrds-www.wharton.upenn.edu/)

    Compustat North America annual financial statement and stock price data.

    ### Academic Resources

    Boston University AC420 course materials covering financial
    ratios, logistic regression and classification metrics.

    ### Development Tools

    - [Google Colab](https://colab.research.google.com/) — Data analysis and model development.
    - [Pandas](https://pandas.pydata.org/) — Data cleaning and manipulation.
    - [NumPy](https://numpy.org/) — Numerical operations.
    - [Scikit-learn](https://scikit-learn.org/) — Logistic regression, standardization and evaluation.
    - [Joblib](https://joblib.readthedocs.io/) — Saving and loading the trained model.
    - [Plotly](https://plotly.com/python/) — Interactive charts.
    - [GitHub](https://github.com/znensey/Project_AC420) — Project repository.
    - [Streamlit](https://streamlit.io/) — Dashboard development and deployment.

    ### Artificial Intelligence Disclosure

    We used ChatGPT to assist with selected parts of our Python
    code, debugging and understanding technical implementation.

    **Example 1: Matching future stock prices**

    AI assisted with understanding how to match each company's
    current stock price with its stock price three years later.
    This involved shifting fiscal years and merging datasets
    using company identifiers.
    """)

    st.code("""
future_prices['Fiscal_Year'] = future_prices['Fiscal_Year'] - 3

price_data = price_data.merge(
    future_prices,
    on=['Company_ID', 'Fiscal_Year'],
    how='left',
    validate='one_to_one'
)
    """, language="python")

    st.markdown("""
    **Example 2: Data standardization**

    AI assisted with understanding how to standardize training
    and testing data correctly without using testing information
    to calculate scaling parameters.
    """)

    st.code("""
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
    """, language="python")

    st.markdown("""
    **Dashboard Development**

    We also used AI to assist with Streamlit code, debugging,
    organizing dashboard tabs, selecting appropriate visualizations
    and improving the dashboard layout for desktop and mobile users.
    """)

# TAB 7: SOURCE CODE
with t7:
    st.header("Source Code")

    st.subheader("Streamlit Application Code")

    with open("app.py", "r", encoding="utf-8") as file:
        code = file.read()

    st.code(code, language="python")
    st.download_button("Download Streamlit Code", code, file_name="app.py")

    st.divider()
    st.subheader("Colab Research Code")

    filename = "final_AC420_Project (1).ipynb"

    with open(filename, "r", encoding="utf-8") as file:
        notebook = json.load(file)

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            st.code("".join(cell["source"]), language="python")

    with open(filename, "rb") as file:
        st.download_button("Download Colab Notebook", file.read(), file_name=filename)

st.divider()
st.caption("Boston University | AC420 | Financial Analytics")
