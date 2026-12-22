# CorpusForge – Mini Demonstration Workflow

## Objective

Demonstrate how raw documents are converted into a clean, validated training dataset for an open-source LLM.

**Example domain:** AWS basics  
**Training objective:** Continued Pre-training (CPT)  
**Input files:** Two small text files and one PDF (the PDF is optional for this demo).

---

## 1. Sample input files

Create a folder named `raw_documents/` and add these files.

### `aws_s3.txt`

```text
AWS S3

Amazon S3 is an object storage service.
It allows users to store and retrieve data using buckets and objects.

Home | AWS | Products
Cookie Policy
```

### `aws_s3_duplicate.txt`

```text
Amazon S3 is an object storage service.
It allows users to store and retrieve data using buckets and objects.
```

### `aws_ec2.txt`

```text
AWS EC2

Amazon Elastic Compute Cloud (EC2) provides resizable compute capacity
in the cloud. Users can launch virtual servers called instances.

Footer: Privacy | Terms | Contact
```

The first two files contain duplicate information. The files also contain some unnecessary footer and navigation text.

---

## 2. Workflow demonstration

### Step 1 – Upload

Upload all three files through the application.

**Input:**
- `aws_s3.txt`
- `aws_s3_duplicate.txt`
- `aws_ec2.txt`

**Expected result:**

```text
Files received: 3
Upload status: Successful
```

### Step 2 – Extract

Extract text from each uploaded file.

For this example, the files are TXT, so extraction is straightforward. The same application can use PDF, DOCX, Excel, CSV, and JSON-specific extractors.

**Extracted content example:**

```text
Document 1:
AWS S3

Amazon S3 is an object storage service.
It allows users to store and retrieve data using buckets and objects.

Home | AWS | Products
Cookie Policy
```

**Expected result:**

```text
Documents extracted: 3
Extraction failures: 0
```

### Step 3 – Clean

Remove unwanted content and normalize whitespace.

**Before:**

```text
AWS S3

Amazon S3 is an object storage service.

Home | AWS | Products
Cookie Policy
```

**After:**

```text
AWS S3

Amazon S3 is an object storage service.
```

For this demo, configure simple rules to remove known navigation and footer lines. In a real application, cleaning rules should be configurable and should avoid removing meaningful technical content.

### Step 4 – Deduplicate

Compare the cleaned document contents.

`aws_s3.txt` and `aws_s3_duplicate.txt` contain the same information after cleaning.

Use a SHA-256 hash of normalized content to identify exact duplicates.

**Expected result:**

| Metric | Count |
|---|---:|
| Documents before deduplication | 3 |
| Duplicate documents found | 1 |
| Unique documents remaining | 2 |

Keep a record of the duplicate and its source file rather than silently losing provenance.

### Step 5 – Filter

Apply basic quality checks.

Example rules:

- Remove empty documents.
- Reject documents below a configured minimum length.
- Check for extraction errors.
- Detect unusually repetitive content.
- Keep relevant AWS technical content.

**Expected result:**

```text
Documents checked: 2
Documents accepted: 2
Documents rejected: 0
```

For a live demo, you can add a fourth file containing only whitespace to show how an empty document is rejected.

### Step 6 – Validate

Check that every accepted record has the required fields and valid content.

For CPT, the required field is `text`.

**Example validation:**

```python
def validate_record(record):
    if not isinstance(record, dict):
        return False

    if not isinstance(record.get("text"), str):
        return False

    if not record["text"].strip():
        return False

    return True
```

**Expected result:**

```text
Records checked: 2
Valid records: 2
Invalid records: 0
Validation status: Passed
```

### Step 7 – Transform

Convert the accepted documents into a JSONL file for Continued Pre-training.

Create `aws_cpt_dataset.jsonl`:

```jsonl
{"text":"AWS S3\n\nAmazon S3 is an object storage service.\nIt allows users to store and retrieve data using buckets and objects."}
{"text":"AWS EC2\n\nAmazon Elastic Compute Cloud (EC2) provides resizable compute capacity in the cloud. Users can launch virtual servers called instances."}
```

Each line is an independent JSON object.

The output can be used as input to a suitable Continued Pre-training pipeline after tokenizer-specific preparation and training configuration.

---

## 3. Final workflow summary

```text
              RAW DOCUMENTS
                     |
                     v
                  UPLOAD
              3 files received
                     |
                     v
                  EXTRACT
              3 documents extracted
                     |
                     v
                   CLEAN
          Remove navigation and footers
                     |
                     v
                DEDUPLICATE
             1 duplicate removed
                     |
                     v
                  FILTER
             2 records accepted
                     |
                     v
                 VALIDATE
              2 records valid
                     |
                     v
                 TRANSFORM
                     |
                     v
             aws_cpt_dataset.jsonl
              2 training records
```

## 4. Expected final output structure

```text
corpusforge_demo/
|
|-- raw_documents/
|   |-- aws_s3.txt
|   |-- aws_s3_duplicate.txt
|   |-- aws_ec2.txt
|
|-- processed/
|   |-- extracted_documents.jsonl
|   |-- cleaned_documents.jsonl
|   |-- deduplicated_documents.jsonl
|   |-- aws_cpt_dataset.jsonl
|
|-- reports/
|   |-- processing_report.json
|
```

## 5. Example processing report

```json
{
  "project": "AWS Corpus Demo",
  "training_objective": "Continued Pre-training",
  "files_uploaded": 3,
  "documents_extracted": 3,
  "documents_cleaned": 3,
  "duplicates_removed": 1,
  "documents_filtered_out": 0,
  "valid_records": 2,
  "output_records": 2,
  "output_file": "aws_cpt_dataset.jsonl",
  "status": "success"
}
```

## 6. How to explain this to your manager

You can describe the workflow in simple terms:

> We upload raw documents in different formats, such as PDF, Word, TXT, Excel, and JSON. The system extracts their contents, removes unnecessary information, identifies duplicate records, and filters out low-quality data. It then validates the records and converts them into a structured dataset suitable for a specific LLM training objective, such as Continued Pre-training or Instruction Fine-Tuning.

**Important distinction:** This demo prepares a CPT dataset from raw technical documents. It does not automatically create instruction-response pairs for SFT or chosen/rejected pairs for DPO. Those require appropriately structured source data or a separate generation and human-review process.
