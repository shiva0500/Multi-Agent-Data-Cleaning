import streamlit as st
import pandas as pd
import tempfile
import os
from orchestrator import Orchestrator

# ----------------- PAGE CONFIG ----------------- #
st.set_page_config(
    page_title="AI Data Cleaner",
    layout="wide"
)

st.title("AI-Powered Data Cleaning Pipeline")
st.write(
    "Upload a noisy CSV → Clean with AI Multi-Agent System → "
    "Understand results via tables → Download clean data"
)

# ----------------- FILE UPLOADER ----------------- #
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file:
    # Read raw file
    raw_df = pd.read_csv(uploaded_file)

    st.subheader("Raw Input Preview")
    st.dataframe(raw_df.head(50), use_container_width=True)

    # Save temporary input file
    tmp_dir = tempfile.mkdtemp()
    input_path = os.path.join(tmp_dir, "input.csv")
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("File uploaded successfully!")

    # ----------------- RUN PIPELINE ----------------- #
    if st.button("Run Cleaning Pipeline"):
        with st.spinner("Running AI Multi-Agent Cleaning Pipeline..."):
            orchestrator = Orchestrator()
            reports = orchestrator.run(input_path)

        cleaned_df = orchestrator.ctx["df"]

        st.success("Cleaning completed successfully!")

        # =====================================================
        # SECTION 1 — SUMMARY
        # =====================================================
        st.subheader("Cleaning Summary")

        c1, c2, c3 = st.columns(3)
        c1.metric("Domain Detected", reports.get("domain", "Unknown"))
        c2.metric("Rows (Before)", len(raw_df))
        c3.metric("Rows (After)", len(cleaned_df))

        st.divider()

        # =====================================================
        # SECTION 2 — DATA QUALITY IMPROVEMENT (TABLES)
        # =====================================================
        st.subheader("Data Quality Improvement")

        missing_summary = pd.DataFrame({
            "Type": ["Missing Values"],
            "Before Cleaning": [raw_df.isna().sum().sum()],
            "After Cleaning": [cleaned_df.isna().sum().sum()]
        })

        duplicate_summary = pd.DataFrame({
            "Type": ["Duplicate Rows"],
            "Before Cleaning": [raw_df.duplicated().sum()],
            "After Cleaning": [cleaned_df.duplicated().sum()]
        })

        st.write("**Missing Values Reduction**")
        st.dataframe(missing_summary, use_container_width=True)

        st.write("**Duplicate Rows Removal**")
        st.dataframe(duplicate_summary, use_container_width=True)

        st.divider()

        # =====================================================
        # SECTION 3 — FORMATTING APPLIED (TABLE)
        # =====================================================
        if reports.get("format_applied"):
            st.subheader("Formatting Applied by Agents")

            format_df = pd.DataFrame(
                reports["format_applied"].items(),
                columns=["Column", "Format Applied"]
            )

            st.dataframe(format_df, use_container_width=True)

        # =====================================================
        # SECTION 4 — IMPUTATION STRATEGIES (TABLE)
        # =====================================================
        if reports.get("imputation_summary"):
            st.subheader("Imputation Strategies Used")

            rows = []
            for col, info in reports["imputation_summary"].items():
                rows.append([
                    col,
                    info.get("strategy", "Most Frequent"),
                    info.get("imputed_with")
                ])

            impute_df = pd.DataFrame(
                rows,
                columns=["Column", "Strategy", "Value Used"]
            )

            st.dataframe(impute_df, use_container_width=True)

        st.divider()

        # =====================================================
        # SECTION 5 — FINAL QUALITY CHECK
        # =====================================================
        st.subheader("Final Data Quality Check")

        final_check = pd.DataFrame({
            "Issue": ["Remaining Nulls", "Negative Values"],
            "Count": [
                cleaned_df.isnull().sum().sum(),
                (cleaned_df.select_dtypes(include="number") < 0).sum().sum()
            ]
        })

        st.dataframe(final_check, use_container_width=True)

        if final_check["Count"].sum() == 0:
            st.success("All quality checks passed. Dataset is clean ✅")

        st.divider()

        # =====================================================
        # SECTION 6 — CLEANED DATA PREVIEW & DOWNLOAD
        # =====================================================
        st.subheader("Cleaned Data Preview")
        st.dataframe(cleaned_df.head(50), use_container_width=True)

        st.download_button(
            label="Download Cleaned CSV",
            data=cleaned_df.to_csv(index=False),
            file_name="cleaned_output.csv",
            mime="text/csv"
        )

else:
    st.info("Please upload a CSV file to begin.")
