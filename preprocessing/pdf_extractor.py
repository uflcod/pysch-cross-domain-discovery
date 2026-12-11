from pathlib import Path

import pandas as pd
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DOMAIN_FOLDERS = {
    "solitude": DATA_DIR / "solitude",
    "gerotranscendence": DATA_DIR / "gerotranscendence",
}


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text from all pages of a PDF."""

    try:
        reader = PdfReader(pdf_path)

        pages = []

        for page in reader.pages:
            text = page.extract_text()

            if text:
                pages.append(text)

        return "\n".join(pages)

    except Exception as error:
        print(f"ERROR: {pdf_path.name}")
        print(f"       {error}")
        return ""


def process_domain(domain: str, folder: Path) -> list[dict]:
    """Extract text from all PDFs belonging to one domain."""

    records = []

    pdf_files = sorted(folder.glob("*.pdf"))

    print(f"\nDomain: {domain}")
    print(f"PDFs found: {len(pdf_files)}")

    for index, pdf_path in enumerate(pdf_files, start=1):

        print(
            f"[{index}/{len(pdf_files)}] "
            f"{pdf_path.name}"
        )

        text = extract_pdf_text(pdf_path)

        records.append(
            {
                "document_id": f"{domain}_{index:04d}",
                "domain": domain,
                "filename": pdf_path.name,
                "text": text,
                "character_count": len(text),
            }
        )

    return records


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    for domain, folder in DOMAIN_FOLDERS.items():

        if not folder.exists():
            print(f"Folder not found: {folder}")
            continue

        records.extend(
            process_domain(domain, folder)
        )

    df = pd.DataFrame(records)

    if df.empty:
        print("\nNo PDFs were processed.")
        return

    output_file = OUTPUT_DIR / "documents.csv"

    df.to_csv(output_file, index=False)

    print("\n==============================")
    print("PDF EXTRACTION SUMMARY")
    print("==============================")

    print("\nDocuments by domain:")
    print(df["domain"].value_counts())

    print(f"\nTotal documents: {len(df)}")

    empty = (df["character_count"] == 0).sum()

    print(f"Empty documents: {empty}")

    print("\nCharacter count statistics:")
    print(
        df.groupby("domain")["character_count"]
        .describe()
        .round(0)
    )

    print(f"\nSaved to:\n{output_file}")


if __name__ == "__main__":
    main()