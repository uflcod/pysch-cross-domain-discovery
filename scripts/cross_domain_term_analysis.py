"""Cross-Domain Term Analysis.

Find shared unigrams and bigrams across two sets of PDF articles, independently
of bridge-penalized logistic regression. Regression coefficients identify
domain-discriminative terms; they do not determine vocabulary overlap.

Call main(files_a, files_b) with Streamlit UploadedFile objects (or seekable PDFs).
Returns a dictionary of three pandas DataFrames: shared_terms,
domain_a_features, and domain_b_features.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from collections import Counter
import pymupdf as fitz
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score

DOMAIN_A = "domain_a"
DOMAIN_B = "domain_b"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 250
CHUNK_OVERLAP = 50
MIN_DF = 2
MAX_DF = 0.95
MAX_FEATURES = 500
BRIDGE_Q = 1.5
LAMBDA = 0.01
ASSOCIATION_THRESHOLD = 0.10  # For interpreting coefficients ONLY.

CUSTOM_STOP_WORDS = {
    "et", "al", "doi", "http", "https", "www",
    "copyright", "publisher", "journal", "references",
}
STOP_WORDS = sorted(set(TfidfVectorizer(stop_words="english").get_stop_words()) | CUSTOM_STOP_WORDS)
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z'-]+\b"


def extract_pdf_text(pdf_file):
    """Extract PDF text and remove repeated short margin lines and references.

    Headers/footers are removed only when repeated on multiple pages in the
    outer page margins. Reference removal requires a standalone heading late
    in the document; ambiguous headings are preserved.
    """
    pdf_file.seek(0)
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    try:
        pages = []
        margin_counts = Counter()
        for page in doc:
            lines = []
            for block in page.get_text("blocks"):
                if len(block) < 7 or block[6] != 0:
                    continue
                x0, y0, x1, y1, content = block[:5]
                for raw_line in content.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    margin = y1 < page.rect.height * 0.09 or y0 > page.rect.height * 0.91
                    normalized = re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.lower()))
                    lines.append((line, normalized, margin))
                    if margin and len(line) <= 110:
                        margin_counts[normalized] += 1
            pages.append(lines)
        texts = []
        for lines in pages:
            kept = [line for line, norm, margin in lines
                    if not (margin and len(line) <= 110 and margin_counts[norm] >= 2)]
            texts.append("\n".join(kept))
        text = "\n".join(texts)
        lines = text.splitlines()
        # Only trim a standalone bibliography heading in the final 40%.
        for i, line in enumerate(lines):
            if i > len(lines) * 0.6 and re.fullmatch(
                r"\s*(references|bibliography|works cited)\s*", line, re.I
            ):
                text = "\n".join(lines[:i])
                break
        return text
    finally:
        doc.close()


def clean_text(text):
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\s*\n\s*", "", text)
    return re.sub(r"\s+", " ", text).strip()


def load_articles(files_a, files_b):
    records = []
    for domain, files in ((DOMAIN_A, files_a), (DOMAIN_B, files_b)):
        for article_number, uploaded_file in enumerate(files, start=1):
            uploaded_file.seek(0)
            text = clean_text(extract_pdf_text(uploaded_file))
            if not text:
                print(f"WARNING: No extractable text in {uploaded_file.name}")
                continue
            records.append({
                "article_id": f"{domain}_{article_number:03d}",
                "domain": domain,
                "filename": uploaded_file.name,
                "text": text,
                "word_count": len(text.split()),
            })
    return pd.DataFrame(records)


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not 0 <= overlap < chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def build_chunk_dataframe(articles_df):
    records = []
    for _, article in articles_df.iterrows():
        for i, chunk in enumerate(chunk_text(article["text"]), start=1):
            records.append({
                "article_id": article["article_id"],
                "domain": article["domain"],
                "filename": article["filename"],
                "chunk_id": f"{article['article_id']}_chunk_{i:03d}",
                "text": chunk,
            })
    return pd.DataFrame(records)


def regression_vectorizer():
    return TfidfVectorizer(
        lowercase=True, stop_words=STOP_WORDS, ngram_range=(1, 2),
        min_df=MIN_DF, max_df=MAX_DF, max_features=MAX_FEATURES,
        sublinear_tf=True, token_pattern=TOKEN_PATTERN,
    )


def extract_all_term_statistics(articles_df):
    """Count all eligible unigrams/bigrams in original articles.

    No min_df, max_df or max_features filters. Counts are not duplicated by
    overlapping chunks. Counts and article coverage are computed independently
    of the regression model.
    """
    vectorizer = CountVectorizer(
        lowercase=True, stop_words=STOP_WORDS, ngram_range=(1, 2),
        min_df=1, max_df=1.0, max_features=None,
        token_pattern=TOKEN_PATTERN,
    )
    matrix = vectorizer.fit_transform(articles_df["text"])
    terms = vectorizer.get_feature_names_out()
    records = {"feature": terms}
    domain_array = articles_df["domain"].to_numpy()
    for domain in (DOMAIN_A, DOMAIN_B):
        subset = matrix[domain_array == domain]
        records[f"{domain}_frequency"] = np.asarray(subset.sum(axis=0)).ravel().astype(int)
        records[f"{domain}_article_count"] = np.asarray((subset > 0).sum(axis=0)).ravel().astype(int)
    stats = pd.DataFrame(records)
    stats["shared"] = (
        (stats["domain_a_frequency"] > 0)
        & (stats["domain_b_frequency"] > 0)
    )
    return stats


def bridge_objective_and_gradient(params, X, y, lambda_value, q):
    """Average logistic loss + smoothed bridge penalty, with exact gradient."""
    intercept, beta = params[0], params[1:]
    z = intercept + X @ beta
    nll = np.mean(np.logaddexp(0, z) - y * z)
    smooth = beta * beta + 1e-8
    penalty = lambda_value * np.sum(smooth ** (q / 2))
    error = expit(z) - y
    gradient = np.empty_like(params)
    gradient[0] = np.mean(error)
    gradient[1:] = (
        (X.T @ error) / len(y)
        + lambda_value * q * beta * smooth ** (q / 2 - 1)
    )
    return float(nll + penalty), gradient


def fit_bridge_logistic(X, y, lambda_value=LAMBDA, q=BRIDGE_Q):
    if np.unique(y).size < 2:
        raise ValueError("Training requires articles from both domains")
    initial_params = np.zeros(X.shape[1] + 1)
    result = minimize(
        bridge_objective_and_gradient, initial_params,
        args=(X, y, lambda_value, q), method="L-BFGS-B", jac=True,
        options={"maxiter": 5000, "maxfun": 50000, "ftol": 1e-8, "gtol": 1e-6},
    )
    if not result.success:
        print("WARNING: optimizer did not fully converge:", result.message)
    return result.x[0], result.x[1:], result


def predict_probability(X, intercept, coefficients):
    return expit(intercept + X @ coefficients)


def classify_features(feature_df):
    """Separate occurrence overlap from statistical association."""
    result = feature_df.copy()
    result["occurrence_classification"] = np.where(
        result["shared"], "shared", "domain-specific occurrence"
    )
    result["regression_association"] = "not in regression model"
    fitted = result["coefficient"].notna()
    result.loc[fitted, "regression_association"] = "weak/non-discriminative"
    result.loc[fitted & (result["coefficient"] < -ASSOCIATION_THRESHOLD),
               "regression_association"] = "domain_a-associated"
    result.loc[fitted & (result["coefficient"] > ASSOCIATION_THRESHOLD),
               "regression_association"] = "domain_b-associated"
    return result


def article_level_evaluation(chunks_df):
    results = []
    for test_article in chunks_df["article_id"].unique():
        train = chunks_df[chunks_df["article_id"] != test_article]
        test = chunks_df[chunks_df["article_id"] == test_article]
        if train["domain"].nunique() != 2:
            continue
        vectorizer = regression_vectorizer()
        try:
            X_train = vectorizer.fit_transform(train["text"]).toarray()
        except ValueError as exc:
            print(f"WARNING: Skipping {test_article}: {exc}")
            continue
        X_test = vectorizer.transform(test["text"]).toarray()
        y_train = (train["domain"] == DOMAIN_B).astype(int).to_numpy()
        y_test = (test["domain"] == DOMAIN_B).astype(int).to_numpy()
        intercept, coefficients, _ = fit_bridge_logistic(X_train, y_train)
        probabilities = predict_probability(X_test, intercept, coefficients)
        predicted_chunks = (probabilities >= 0.5).astype(int)
        article_probability = float(probabilities.mean())
        predicted_domain = DOMAIN_B if article_probability >= 0.5 else DOMAIN_A
        results.append({
            "test_article": test_article,
            "actual_domain": test["domain"].iloc[0],
            "number_of_test_chunks": len(test),
            "chunk_accuracy": accuracy_score(y_test, predicted_chunks),
            "mean_domain_b_probability": article_probability,
            "predicted_domain": predicted_domain,
            "article_correct": int(predicted_domain == test["domain"].iloc[0]),
        })
    df = pd.DataFrame(results)
    if not df.empty:
        actual = (df["actual_domain"] == DOMAIN_B).astype(int)
        predicted = (df["predicted_domain"] == DOMAIN_B).astype(int)
        print("Article-level accuracy:", round(accuracy_score(actual, predicted), 4))
        if actual.nunique() == 2:
            print("Balanced accuracy:", round(balanced_accuracy_score(actual, predicted), 4))
    return df


def main(files_a, files_b):
    """Return complete shared and domain-associated term tables."""
    print("\n=== CROSS-DOMAIN TERM ANALYSIS ===")
    articles_df = load_articles(files_a, files_b)
    if articles_df.empty or articles_df["domain"].nunique() != 2:
        raise ValueError("Upload at least one readable PDF for each domain")
    articles_df.to_csv(OUTPUT_DIR / "extracted_articles.csv", index=False)
    print("Articles:", len(articles_df))

    chunks_df = build_chunk_dataframe(articles_df)
    chunks_df.to_csv(OUTPUT_DIR / "chunks.csv", index=False)
    print("Chunks:", len(chunks_df))

    # Core change: retrieve shared vocabulary independently of TF-IDF filtering.
    all_terms_df = extract_all_term_statistics(articles_df)
    print("All vocabulary features:", len(all_terms_df))
    print("Terms shared across both domains:", int(all_terms_df["shared"].sum()))

    vectorizer = regression_vectorizer()
    X = vectorizer.fit_transform(chunks_df["text"]).toarray()
    y = (chunks_df["domain"] == DOMAIN_B).astype(int).to_numpy()
    print("Regression feature matrix:", X.shape)
    intercept, coefficients, optimization_result = fit_bridge_logistic(X, y)
    print("Optimization success:", optimization_result.success)
    print("Final objective:", optimization_result.fun)

    regression_df = pd.DataFrame({
        "feature": vectorizer.get_feature_names_out(),
        "coefficient": coefficients,
    })
    feature_df = all_terms_df.merge(regression_df, on="feature", how="left")
    feature_df["abs_coefficient"] = feature_df["coefficient"].abs()
    feature_df = classify_features(feature_df)
    feature_df.to_csv(OUTPUT_DIR / "all_term_statistics.csv", index=False)

    # All shared terms, independent of regression coefficient size.
    shared_features = feature_df[feature_df["shared"]].copy()
    shared_features = shared_features.sort_values(
        ["domain_a_article_count", "domain_b_article_count",
         "domain_a_frequency", "domain_b_frequency", "feature"],
        ascending=[False, False, False, False, True],
    )
    shared_features.to_csv(OUTPUT_DIR / "shared_terms.csv", index=False)
    # Retain previous CSV name for any existing Streamlit UI that expects it.
    shared_features.to_csv(OUTPUT_DIR / "shared_candidate_features.csv", index=False)

    model_features = feature_df[feature_df["coefficient"].notna()].copy()
    model_features.sort_values("abs_coefficient", ascending=False).to_csv(
        OUTPUT_DIR / "feature_coefficients.csv", index=False
    )

    # Domain-associated features are determined by the regression coefficients,
    # not by shared-term occurrence. A term can be shared and domain-associated.
    domain_a_features = (
        model_features[
            model_features["regression_association"] == "domain_a-associated"
        ]
        .sort_values("coefficient", ascending=True)
        .copy()
    )
    domain_b_features = (
        model_features[
            model_features["regression_association"] == "domain_b-associated"
        ]
        .sort_values("coefficient", ascending=False)
        .copy()
    )
    domain_a_features.to_csv(OUTPUT_DIR / "domain_a_features.csv", index=False)
    domain_b_features.to_csv(OUTPUT_DIR / "domain_b_features.csv", index=False)

    performance_df = article_level_evaluation(chunks_df)
    performance_df.to_csv(OUTPUT_DIR / "model_performance.csv", index=False)
    print("\nShared terms saved:", len(shared_features))
    print("Outputs written to:", OUTPUT_DIR)
    return {
        "shared_terms": shared_features,
        "domain_a_features": domain_a_features,
        "domain_b_features": domain_b_features,
    }
