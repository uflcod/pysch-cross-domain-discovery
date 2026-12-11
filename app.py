"""Streamlit interface for Cross Domain Discovery."""

import streamlit as st

from scripts.cross_domain_term_analysis import main as run_term_analysis


st.set_page_config(
    page_title="Cross Domain Discovery",
    page_icon="🔗",
    layout="wide"
)

st.title("Cross Domain Discovery")

st.caption(
    "Explore conceptual connections and relationships "
    "between two research domains."
)


# --------------------------------------------------
# INPUT DOMAINS
# --------------------------------------------------

left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):

        st.subheader("Research Domain 1")

        domain_a = st.text_input(
            "Domain Name",
            placeholder="Enter research domain",
            key="domain_a"
        )

        files_a = st.file_uploader(
            f"Upload Scientific Literature for {domain_a or 'Research Domain 1'}",
            type=["pdf"],
            accept_multiple_files=True,
            key="a"
        )

        st.caption(f"{len(files_a)} article(s) selected")


with right:
    with st.container(border=True):

        st.subheader("Research Domain 2")

        domain_b = st.text_input(
            "Domain Name",
            placeholder="Enter research domain",
            key="domain_b"
        )

        files_b = st.file_uploader(
            f"Upload Scientific Literature for {domain_b or 'Research Domain 2'}",
            type=["pdf"],
            accept_multiple_files=True,
            key="b"
        )

        st.caption(f"{len(files_b)} article(s) selected")


# --------------------------------------------------
# METHOD SELECTION
# --------------------------------------------------

with st.container(border=True):

    st.subheader("Method Selection")

    methods = st.multiselect(
        "Select one or more methods",
        [
            "Cross-Domain Term Analysis",
        ],
        placeholder="Choose methods for analysis",
    )

    run_analysis = st.button(
        "Run Analysis",
        type="primary"
    )

    if run_analysis:

        st.session_state.pop("term_results", None)
        st.session_state.pop("result_domain_a", None)
        st.session_state.pop("result_domain_b", None)

        if not domain_a.strip() or not domain_b.strip():

            st.warning("Please enter both domain names.")

        elif not methods:

            st.warning("Please select at least one method.")

        elif not files_a or not files_b:

            st.warning(
                "Please upload PDF articles for both domains."
            )

        else:

            if "Cross-Domain Term Analysis" in methods:

                try:

                    with st.spinner(
                        "Running Cross-Domain Term Analysis..."
                    ):

                        for file in files_a + files_b:
                            file.seek(0)

                        st.session_state["term_results"] = (
                            run_term_analysis(files_a, files_b)
                        )

                        st.session_state["result_domain_a"] = (
                            domain_a.strip()
                        )

                        st.session_state["result_domain_b"] = (
                            domain_b.strip()
                        )

                    st.success(
                        "Cross-Domain Term Analysis completed."
                    )

                except Exception as error:

                    st.error(
                        f"Cross-Domain Term Analysis failed: {error}"
                    )


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

with st.container(border=True):

    st.subheader("Results")

    if "term_results" in st.session_state:

        results = st.session_state["term_results"]

        result_domain_a = st.session_state["result_domain_a"]
        result_domain_b = st.session_state["result_domain_b"]

        shared_terms = results["shared_terms"]
        domain_a_features = results["domain_a_features"]
        domain_b_features = results["domain_b_features"]

        st.markdown("### Cross-Domain Term Analysis")

        st.caption(
            f"{result_domain_a} and {result_domain_b}"
        )

        # Comparative result headings

        title_a = (
            f"Terms Associated with {result_domain_a} "
            f"Relative to {result_domain_b}"
        )

        title_b = (
            f"Terms Associated with {result_domain_b} "
            f"Relative to {result_domain_a}"
        )

        # Summary metrics

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Shared Terms",
            len(shared_terms)
        )

        col2.metric(
            title_a,
            len(domain_a_features)
        )

        col3.metric(
            title_b,
            len(domain_b_features)
        )

        # Result tabs

        tab1, tab2, tab3 = st.tabs([
            "Shared Terms",
            f"{result_domain_a} Associated Terms",
            f"{result_domain_b} Associated Terms"
        ])

        # Display column names

        column_names = {
            "feature": "Term",

            "domain_a_frequency":
                f"{result_domain_a} Frequency",

            "domain_b_frequency":
                f"{result_domain_b} Frequency",

            "domain_a_article_count":
                f"{result_domain_a} Article Count",

            "domain_b_article_count":
                f"{result_domain_b} Article Count",

            "shared": "Shared",

            "coefficient": "Regression Coefficient",

            "abs_coefficient": "Absolute Coefficient",

            "occurrence_classification":
                "Occurrence Classification",

            "regression_association":
                "Domain Association",
        }

        # --------------------------------------------------
        # SHARED TERMS
        # --------------------------------------------------

        with tab1:

            st.markdown("#### Shared Terms")

            st.caption(
                "Terms occurring in the literature of both domains. "
                "Lexical overlap does not establish conceptual equivalence."
            )

            if shared_terms.empty:

                st.info("No shared terms were identified.")

            else:

                st.dataframe(
                    shared_terms.rename(columns=column_names),
                    use_container_width=True,
                    hide_index=True
                )

            st.download_button(
                "Download Shared Terms CSV",
                data=shared_terms.to_csv(index=False),
                file_name="shared_terms.csv",
                mime="text/csv",
                key="download_shared_terms"
            )

        # --------------------------------------------------
        # DOMAIN A ASSOCIATED TERMS
        # --------------------------------------------------

        with tab2:

            st.markdown(f"#### {title_a}")

            st.caption(
                f"Terms associated with the {result_domain_a} "
                f"literature relative to the {result_domain_b} "
                "literature, based on negative regression "
                "coefficients meeting the configured "
                "association threshold."
            )

            if domain_a_features.empty:

                st.info(
                    f"No terms associated with {result_domain_a} "
                    f"relative to {result_domain_b} met the "
                    "configured association threshold."
                )

            else:

                st.dataframe(
                    domain_a_features.rename(columns=column_names),
                    use_container_width=True,
                    hide_index=True
                )

            st.download_button(
                f"Download {result_domain_a} Associated Terms CSV",
                data=domain_a_features.to_csv(index=False),
                file_name="domain_a_associated_terms.csv",
                mime="text/csv",
                key="download_domain_a"
            )

        # --------------------------------------------------
        # DOMAIN B ASSOCIATED TERMS
        # --------------------------------------------------

        with tab3:

            st.markdown(f"#### {title_b}")

            st.caption(
                f"Terms associated with the {result_domain_b} "
                f"literature relative to the {result_domain_a} "
                "literature, based on positive regression "
                "coefficients meeting the configured "
                "association threshold."
            )

            if domain_b_features.empty:

                st.info(
                    f"No terms associated with {result_domain_b} "
                    f"relative to {result_domain_a} met the "
                    "configured association threshold."
                )

            else:

                st.dataframe(
                    domain_b_features.rename(columns=column_names),
                    use_container_width=True,
                    hide_index=True
                )

            st.download_button(
                f"Download {result_domain_b} Associated Terms CSV",
                data=domain_b_features.to_csv(index=False),
                file_name="domain_b_associated_terms.csv",
                mime="text/csv",
                key="download_domain_b"
            )

    else:

        st.info("Analysis results will appear here.")